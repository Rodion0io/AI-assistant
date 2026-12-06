import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import httpx
import pytest

from assistant.capabilities.external import github_create_branch_tool
from assistant.capabilities.tools import Arguments, CapabilityTool, text_property
from assistant.core import (
    AgentRequest,
    AgentResult,
    AgentStatus,
    JsonValue,
    Message,
    MessageRole,
    Tool,
    ToolContext,
    WorkspaceBinding,
)
from assistant.dev_cli import DevelopmentHistoryStore
from assistant.harness import git as sandbox_git
from assistant.harness import local as local_harness
from assistant.harness.gateway import GatewayConfig
from assistant.harness.local import _project_argument
from assistant.harness.sandbox import _DockerResult
from assistant.harness.workspace import WorkspaceRoot
from config.sandbox import git_transfer


def test_numbered_project_reply_selects_the_path_and_keeps_the_branch_name(
    tmp_path: Path,
) -> None:
    project = tmp_path / "My project"
    text = f'1 - {project} 2 - "test@'
    assert _project_argument(text, enabled=True) == (str(project), '"test@')
    assert _project_argument(text, enabled=False) is None


def test_absolute_project_path_can_be_followed_by_branch_creation(tmp_path: Path) -> None:
    project = tmp_path / "My project"
    project.mkdir()
    action = 'создай ветку для этого репозитория с названием "test"'
    assert _project_argument(f"{project} {action}", enabled=True) == (str(project), action)
    assert _project_argument(f'"{project}" {action}', enabled=True) == (f'"{project}"', action)


@pytest.mark.parametrize(
    "url", ["https://github.com/Owner/demo", r"https\://github.com/Owner/demo"]
)
def test_branch_request_binds_the_github_url(url: str) -> None:
    request = f'Создай новую ветку с названием "test" в репозитории {url}'
    assert sandbox_git.github_repository_hint(request) == "Owner/demo"


@pytest.mark.asyncio
@pytest.mark.parametrize("base", [None, "release/stable"])
async def test_remote_branch_is_created_from_the_requested_or_default_github_ref(
    base: str | None,
) -> None:
    sha = "a" * 40
    requests: list[tuple[str, str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/repos/Owner/demo")
        requests.append((request.method, path))
        assert request.url.host == "api.github.com"
        assert request.headers["authorization"] == "Bearer test-token"
        if path == "":
            return httpx.Response(200, json={"default_branch": "trunk"})
        if path == f"/git/ref/heads/{base or 'trunk'}":
            return httpx.Response(
                200, json={"ref": f"refs/heads/{base or 'trunk'}", "object": {"sha": sha}}
            )
        assert request.method == "POST" and path == "/git/refs"
        assert json.loads(request.content) == {"ref": "refs/heads/feature/test", "sha": sha}
        return httpx.Response(201, json={"ref": "refs/heads/feature/test"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        tool = github_create_branch_tool(
            client,
            "Owner/demo",
            "test-token",
            WorkspaceBinding("task", "owner", "session"),
            allow_base=base is not None,
        )
        args = {"branch": "feature/test", "base": base} if base else {"branch": "feature/test"}
        result = await tool.execute(args, ToolContext("task", "owner", "session", "step"))

    assert result.ok
    assert requests == [
        *([("GET", "")] if base is None else []),
        ("GET", f"/git/ref/heads/{base or 'trunk'}"),
        ("POST", "/git/refs"),
    ]


@pytest.mark.asyncio
async def test_branch_from_url_clones_once_with_network_and_creates_branches_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://github.com/Owner/demo.git"
    commands: list[tuple[tuple[str, ...], bool]] = []

    async def execute(
        _docker: Path,
        _image: str,
        root: Path,
        command: tuple[str, ...],
        *,
        network: bool = False,
        **options: object,
    ) -> _DockerResult:
        commands.append((command, network))
        if command[-2:] == ("clone", url):
            assert options["writable"] and options["token"] is None
            (root / ".git").mkdir()
        if command[-1] == "remote.origin.url":
            return _DockerResult(0, url, "", False)
        return _DockerResult(0, "", "", False)

    monkeypatch.setattr(sandbox_git, "_run_git_container", execute)
    clones = sandbox_git.GitClones(tmp_path / "docker", "sha256:" + "a" * 64, tmp_path, None)
    binding = WorkspaceBinding("task", "owner", "session")
    tool = clones.tool(binding, "git_create_branch", "Owner/demo")
    for branch in ("test", "second"):
        result = await tool.execute(
            {"branch": branch}, ToolContext("task", "owner", "session", branch)
        )
        assert result.ok

    assert clones.active_root is not None
    assert [(command[-2:], network) for command, network in commands if network] == [
        (("clone", url), True)
    ]
    assert [
        command[-3:] for command, network in commands if not network and "branch" in command
    ] == [
        ("branch", "--", "test"),
        ("branch", "--", "second"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["test@", "тест"])
async def test_git_branch_passes_the_exact_name_to_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branch: str
) -> None:
    (tmp_path / ".git").mkdir()
    commands: list[tuple[str, ...]] = []

    async def execute(
        _self: sandbox_git.DockerGit, command: tuple[str, ...], *, writable: bool
    ) -> _DockerResult:
        assert writable
        commands.append(command)
        return _DockerResult(0, "", "", False)

    monkeypatch.setattr(sandbox_git.DockerGit, "_execute", execute)
    runner = sandbox_git.DockerGit(tmp_path / "docker", "sha256:" + "a" * 64, tmp_path)
    tool = runner.tool(WorkspaceBinding("task", "owner", "session"), None, "git_create_branch")
    result = await tool.execute(
        {"branch": branch},
        ToolContext("task", "owner", "session", "step"),
    )
    assert result.ok
    assert len(commands) == 1 and commands[0][-3:] == ("branch", "--", branch)


@pytest.mark.asyncio
async def test_numbered_branch_followup_enables_native_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    runner = sandbox_git.DockerGit(tmp_path / "docker", "sha256:" + "a" * 64, tmp_path)
    history = DevelopmentHistoryStore()
    previous = AgentRequest("previous", "owner", "session", "Я хочу создать ветку. Что нужно?")
    question = "Укажи путь и имя ветки."
    await history.commit_run(
        previous,
        (Message(MessageRole.USER, previous.text), Message(MessageRole.ASSISTANT, question)),
        AgentResult(previous.task_id, AgentStatus.COMPLETED, question),
    )
    selected: list[str] = []

    async def select(path: str) -> str:
        selected.append(path)
        return "Проект выбран."

    async def run_agent(
        request: AgentRequest, _history: DevelopmentHistoryStore, **kwargs: object
    ) -> AgentResult:
        assert kwargs["required_first_tool"] == "git_create_branch"
        assert selected == [str(tmp_path)]
        assert request.text == '"test@'
        tool = next(
            tool
            for tool in cast(Sequence[Tool], kwargs["tools"])
            if tool.definition.name == "git_create_branch"
        )
        result = await tool.execute(
            {"branch": "wrong"}, ToolContext("reply", "owner", "session", "step")
        )
        assert result.ok
        return AgentResult(request.task_id, AgentStatus.COMPLETED, "Ветка создана.")

    async def execute(
        _self: sandbox_git.DockerGit, command: tuple[str, ...], *, writable: bool
    ) -> _DockerResult:
        assert writable and command[-3:] == ("branch", "--", "test@")
        return _DockerResult(0, "", "", False)

    monkeypatch.setattr(sandbox_git.DockerGit, "_execute", execute)
    monkeypatch.setattr(local_harness, "run_agent", run_agent)
    agent = local_harness.LocalAgent(
        GatewayConfig("http://gateway.example/v1/chat/completions", "model", "key"),
        history,
        (),
        None,
        WorkspaceRoot(tmp_path),
        scoped_tools=lambda binding, _: (runner.tool(binding, None, "git_create_branch"),),
        project_command=select,
    )
    result = await agent.run(
        AgentRequest("reply", "owner", "session", f'1 - {tmp_path} 2 - "test@')
    )
    assert result.text is not None and result.text.startswith("[git_create_branch]")


@pytest.mark.asyncio
async def test_cli_preserves_branch_name_and_pushes_the_previously_created_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".git").mkdir()
    runner = sandbox_git.DockerGit(
        tmp_path / "docker", "sha256:" + "a" * 64, tmp_path, "dummy", True
    )
    commands: list[tuple[str, ...]] = []

    async def execute(
        _self: sandbox_git.DockerGit,
        command: tuple[str, ...],
        *,
        network: bool = False,
        writable: bool,
    ) -> _DockerResult:
        assert network != writable
        commands.append(command)
        return _DockerResult(0, "", "", False)

    async def run_agent(
        request: AgentRequest, _history: DevelopmentHistoryStore, **kwargs: object
    ) -> AgentResult:
        tool_name = "git_create_branch" if request.task_id == "create" else "git_push"
        assert kwargs["required_first_tool"] == tool_name
        tool = next(
            tool
            for tool in cast(Sequence[Tool], kwargs["tools"])
            if tool.definition.name == tool_name
        )
        await tool.execute(
            {"branch": "test2"}, ToolContext(request.task_id, "owner", "session", "step")
        )
        return AgentResult(request.task_id, AgentStatus.COMPLETED, "Incorrect model claim")

    origin = "Owner/demo"
    monkeypatch.setattr(sandbox_git.DockerGit, "_execute", execute)
    monkeypatch.setattr(local_harness, "run_agent", run_agent)
    agent = local_harness.LocalAgent(
        GatewayConfig("http://gateway.example/v1/chat/completions", "model", "key"),
        DevelopmentHistoryStore(),
        (),
        None,
        WorkspaceRoot(tmp_path),
        scoped_tools=lambda binding, _: (
            runner.tool(binding, origin, "git_create_branch"),
            runner.tool(binding, origin, "git_push"),
        ),
        git_origin=lambda: origin,
    )
    created = await agent.run(
        AgentRequest("create", "owner", "session", 'создай ветку с именем "тест2"')
    )
    pushed = await agent.run(AgentRequest("push", "owner", "session", "теперь запушь ее"))
    assert created.text == "[git_create_branch] Git создал локальную ветку «тест2»."
    assert pushed.text == "[git_push] Git отправил ветку «тест2» в Owner/demo."
    assert commands[0][-3:] == ("branch", "--", "тест2")
    assert commands[1][-3:] == ("push", "https://github.com/Owner/demo.git", "--branch=тест2")


def test_transfer_pushes_exact_local_ref_without_reading_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    branch = "refs/heads/тест2"
    sha = "a" * 40
    commands: list[tuple[str, ...]] = []

    def fake_git(*args: str, env: dict[str, str], capture: bool = False) -> str:
        commands.append(args)
        if args[-1] == "--show-object-format":
            return "sha1"
        if "show-ref" in args:
            assert args[-1] == branch
            return sha
        assert "symbolic-ref" not in args
        return ""

    monkeypatch.setattr(git_transfer, "git", fake_git)
    monkeypatch.setattr(
        sys,
        "argv",
        ["git_transfer.py", "push", "https://github.com/Owner/demo.git", "--branch=тест2"],
    )
    git_transfer.main()
    assert commands[-2][-3:] == ("update-ref", branch, sha)
    assert commands[-1][-2:] == ("https://github.com/Owner/demo.git", f"{branch}:{branch}")


@pytest.mark.asyncio
@pytest.mark.parametrize("call_tool", [True, False])
async def test_clone_confirmed_only_after_native_tool_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call_tool: bool
) -> None:
    history = DevelopmentHistoryStore()
    previous = AgentRequest("previous", "owner", "session", "Склонируй репозиторий")
    response = "Пришли ссылку на репозиторий."
    await history.commit_run(
        previous,
        (Message(MessageRole.USER, previous.text), Message(MessageRole.ASSISTANT, response)),
        AgentResult(previous.task_id, AgentStatus.COMPLETED, response),
    )

    async def clone(args: Arguments, _: ToolContext) -> dict[str, JsonValue]:
        assert args["repository"] == "https://github.com/Owner/demo"
        return {"repository": "Owner/demo", "already_cloned": False}

    async def run_agent(
        request: AgentRequest, _history: DevelopmentHistoryStore, **kwargs: object
    ) -> AgentResult:
        assert kwargs["required_first_tool"] == "git_clone"
        if call_tool:
            tool = next(
                tool
                for tool in cast(Sequence[Tool], kwargs["tools"])
                if tool.definition.name == "git_clone"
            )
            await tool.execute(
                {"repository": request.text}, ToolContext("url", "owner", "session", "step")
            )
        return AgentResult(request.task_id, AgentStatus.COMPLETED, "I did it")

    monkeypatch.setattr(local_harness, "run_agent", run_agent)
    agent = local_harness.LocalAgent(
        GatewayConfig("http://gateway.example/v1/chat/completions", "model", "key"),
        history,
        (),
        None,
        WorkspaceRoot(tmp_path),
        scoped_tools=lambda binding, _: (
            CapabilityTool(
                "git_clone",
                "Clone a GitHub repository.",
                {"repository": text_property(250)},
                ["repository"],
                clone,
                binding=binding,
            ),
        ),
    )
    result = await agent.run(
        AgentRequest("url", "owner", "session", "https://github.com/Owner/demo")
    )
    if call_tool:
        assert result.text == "[git_clone] Git создал клон Owner/demo."
    else:
        assert result.status == AgentStatus.FAILED
        assert result.error is not None and result.error.code == "required_tool_not_called"
