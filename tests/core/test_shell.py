"""Shell contracts and native tool against a fake executor; no real OS commands."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from typing import cast

import pytest

from assistant.core import (
    AgentConfig,
    AgentRequest,
    AgentStatus,
    FinishReason,
    InstructionScopedTool,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    ShellExecutor,
    ShellPermission,
    ShellRequest,
    ShellResult,
    ShellType,
    ToolCall,
    ToolContext,
    ToolExecutionError,
    WorkspaceAccessError,
    WorkspaceBinding,
    WorkspaceWritePermission,
)
from assistant.core.agent import CoreAgent
from assistant.core.context import validate_history
from assistant.core.instructions import AgentsLoader
from assistant.core.instructions.skills import LoadSkillTool, SkillsCatalog
from assistant.core.tools import ExecuteShellTool, ToolDispatcher, ToolRegistry
from tests.core.fakes import FakeHistoryStore, ScriptedLLMClient
from tests.core.test_file_mutations import MutationWorkspace
from tests.core.test_skills import SkillWorkspace, document

BINDING = WorkspaceBinding("task", "alice", "conversation")
CONTEXT = ToolContext("task", "alice", "conversation", "call")
REQUEST = AgentRequest("task", "alice", "conversation", "run the permitted command")


@pytest.fixture(autouse=True)
def forbid_host_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("A shell test attempted real host execution")

    for name in (
        "os.system",
        "subprocess.Popen",
        "subprocess.run",
        "asyncio.create_subprocess_shell",
        "asyncio.create_subprocess_exec",
    ):
        monkeypatch.setattr(name, forbidden)


class FakeShellExecutor:
    """Only records requests and optionally mutates in-memory test data."""

    def __init__(self) -> None:
        self._binding = BINDING
        self._shells = tuple(ShellType)
        self.requests: list[tuple[ShellRequest, ShellPermission]] = []
        self.response: ShellResult | None = None
        self.error: Exception | None = None
        self.block = False
        self.started, self.stopped = asyncio.Event(), asyncio.Event()
        self.on_execute: Callable[[ShellRequest], None] | None = None

    @property
    def binding(self) -> WorkspaceBinding:
        return self._binding

    @property
    def available_shells(self) -> tuple[ShellType, ...]:
        return self._shells

    async def execute(self, request: ShellRequest, *, permission: ShellPermission) -> ShellResult:
        assert request.binding == self.binding == permission.binding
        assert (
            request.shell in permission.shells
            and request.working_directory in permission.working_directories
        )
        self.requests.append((request, permission))
        self.started.set()
        try:
            if self.on_execute is not None:
                self.on_execute(request)
            if self.error is not None:
                raise self.error
            if self.block:
                await asyncio.Event().wait()
            return (
                self.response
                if self.response is not None
                else ShellResult(
                    request.tool_call_id,
                    "STDOUT",
                    "STDERR",
                    0,
                )
            )
        finally:
            self.stopped.set()


def grant(
    *,
    directories: tuple[str, ...] = (".", "sub"),
    shells: tuple[ShellType, ...] = tuple(ShellType),
    writes: tuple[str, ...] = (),
) -> ShellPermission:
    return ShellPermission(
        BINDING, shells, directories, WorkspaceWritePermission(BINDING, writes) if writes else None
    )


def args(shell: ShellType = ShellType.BASH) -> dict[str, str]:
    return {"command": "a simulated command; $(literal)\nsecond line", "shell": shell.value}


def result_data(result: object) -> dict[str, object]:
    from assistant.core import ToolResult

    assert isinstance(result, ToolResult) and result.content is not None
    value: dict[str, object] = json.loads(result.content)
    return value


def final() -> LLMResponse:
    return LLMResponse(Message(MessageRole.ASSISTANT, "done"), FinishReason.STOP)


def calls(*items: ToolCall) -> LLMResponse:
    return LLMResponse(Message(MessageRole.ASSISTANT, tool_calls=items), FinishReason.TOOL_CALLS)


def call(call_id: str = "call", directory: str = ".") -> ToolCall:
    return ToolCall(call_id, "execute_shell", json.dumps(args() | {"working_directory": directory}))


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", list(ShellType))
async def test_success_stdout_stderr_available_shells_and_exact_command(shell: ShellType) -> None:
    executor = FakeShellExecutor()
    executor._shells = (shell,)
    typed: ShellExecutor = executor
    permission = grant(shells=(shell,))
    tool = ExecuteShellTool(typed, permission=permission)
    assert isinstance(tool, InstructionScopedTool)
    result = await tool.execute(args(shell), CONTEXT)
    assert result.ok
    data = result_data(result)
    assert data == {
        "tool_call_id": "call",
        "stdout": "STDOUT",
        "stderr": "STDERR",
        "exit_code": 0,
        "timed_out": False,
        "output_truncated": False,
        "outcome_unknown": False,
    }
    request, passed_grant = executor.requests[0]
    assert request.command == args(shell)["command"] and request.shell == shell
    assert request.working_directory == "." and request.timeout_s == 30
    assert passed_grant is permission and request.binding == BINDING
    assert shell.value in tool.definition.description


@pytest.mark.asyncio
async def test_nonzero_exit_is_not_success_or_retried() -> None:
    executor = FakeShellExecutor()
    executor.response = ShellResult("call", "partial output", "diagnostic", 7)
    result = await ExecuteShellTool(executor, permission=grant()).execute(args(), CONTEXT)
    assert not result.ok and result.error is not None and result.error.code == "shell_exit_nonzero"
    assert result_data(result)["exit_code"] == 7
    assert result_data(result)["stderr"] == "diagnostic" and len(executor.requests) == 1


@pytest.mark.asyncio
async def test_unavailable_shell_and_capability_change_never_execute() -> None:
    executor = FakeShellExecutor()
    executor._shells = (ShellType.BASH,)
    tool = ExecuteShellTool(executor, permission=grant())
    result = await tool.execute(args(ShellType.POWERSHELL), CONTEXT)
    assert result.error is not None and result.error.code == "shell_unavailable"
    executor._shells = (ShellType.ZSH,)
    result = await tool.execute(args(), CONTEXT)
    assert result.error is not None and result.error.code == "shell_unavailable"
    assert executor.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("permission", [None, grant(shells=()), grant(directories=("other",))])
async def test_no_trusted_permission_prevents_executor_io(
    permission: ShellPermission | None,
) -> None:
    executor = FakeShellExecutor()
    result = await ExecuteShellTool(executor, permission=permission).execute(args(), CONTEXT)
    assert result.error is not None and result.error.code == "shell_not_allowed"
    assert executor.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["task_id", "user_id", "conversation_id"])
async def test_scope_and_executor_rebinding_prevent_io(field: str) -> None:
    executor = FakeShellExecutor()
    tool = ExecuteShellTool(executor, permission=grant())
    with pytest.raises(WorkspaceAccessError):
        await tool.execute(args(), replace(CONTEXT, **{field: "other"}))
    executor._binding = replace(BINDING, **{field: "other"})
    with pytest.raises(WorkspaceAccessError):
        await tool.execute(args(), CONTEXT)
    assert executor.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["", "../escape", "/host", "sub/../other", "C:/secret", "a\\b", "a\x00b"]
)
async def test_invalid_working_directory(path: str) -> None:
    executor = FakeShellExecutor()
    result = await ExecuteShellTool(executor, permission=grant()).execute(
        args() | {"working_directory": path}, CONTEXT
    )
    assert result.error is not None and result.error.code == "invalid_path"
    assert executor.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"command": ""},
        {"command": "a\x00b"},
        {"timeout_s": 0},
        {"timeout_s": True},
        {"timeout_s": float("inf")},
        {"timeout_s": 31},
        {"max_output_chars": 0},
        {"max_output_chars": True},
        {"max_output_chars": 32_001},
    ],
)
async def test_bad_arguments_never_execute(change: dict[str, object]) -> None:
    from assistant.core import JsonValue

    executor = FakeShellExecutor()
    arguments = cast("dict[str, JsonValue]", args() | change)
    result = await ExecuteShellTool(executor, permission=grant()).execute(arguments, CONTEXT)
    assert result.error is not None and result.error.code == "invalid_arguments"
    assert executor.requests == []


@pytest.mark.asyncio
async def test_command_limit_and_lowered_timeout_output_are_forwarded() -> None:
    executor = FakeShellExecutor()
    result = await ExecuteShellTool(executor, permission=grant(), max_command_chars=2).execute(
        args(), CONTEXT
    )
    assert result.error is not None and result.error.code == "shell_command_limit"
    assert executor.requests == []
    result = await ExecuteShellTool(executor, permission=grant()).execute(
        {"command": "fake", "shell": "bash", "timeout_s": 1, "max_output_chars": 3},
        CONTEXT,
    )
    assert result.ok and result_data(result)["stdout"] == "STD"
    assert result_data(result)["stderr"] == "" and result_data(result)["output_truncated"] is True
    assert executor.requests[0][0].max_output_chars == 3 and executor.requests[0][0].timeout_s == 1


@pytest.mark.asyncio
async def test_serialized_output_limit_including_escaped_characters() -> None:
    executor = FakeShellExecutor()
    executor.response = ShellResult("call", "\x00" * 1000, "stderr", 0)
    result = await ExecuteShellTool(executor, permission=grant(), max_result_chars=250).execute(
        args(), CONTEXT
    )
    assert result.ok and len(result.content or "") <= 250
    assert result_data(result)["output_truncated"] is True
    result = await ExecuteShellTool(executor, permission=grant(), max_result_chars=1).execute(
        args(), CONTEXT
    )
    assert result.error is not None and result.error.code == "shell_output_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response,code",
    [
        (ShellResult("call", timed_out=True, outcome_unknown=True), "shell_timeout"),
        (ShellResult("call", outcome_unknown=True), "shell_outcome_unknown"),
        (ShellResult("wrong", exit_code=0), "shell_protocol_error"),
    ],
)
async def test_executor_flags_and_id_are_checked(response: ShellResult, code: str) -> None:
    executor = FakeShellExecutor()
    executor.response = response
    result = await ExecuteShellTool(executor, permission=grant()).execute(args(), CONTEXT)
    assert result.error is not None and result.error.code == code
    assert result_data(result)["tool_call_id"] == CONTEXT.tool_call_id
    assert len(executor.requests) == 1


@pytest.mark.asyncio
async def test_malformed_executor_result_cannot_be_success() -> None:
    executor = FakeShellExecutor()
    malformed = ShellResult("call", exit_code=0)
    object.__setattr__(malformed, "exit_code", True)
    executor.response = malformed
    result = await ExecuteShellTool(executor, permission=grant()).execute(args(), CONTEXT)
    assert result.error is not None and result.error.code == "shell_protocol_error"
    assert result_data(result)["outcome_unknown"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,code",
    [
        (RuntimeError("/host/secret"), "shell_executor_error"),
        (TimeoutError("/host/secret"), "shell_timeout"),
        (
            ToolExecutionError(OperationError("shell_unavailable", "/host/secret")),
            "shell_unavailable",
        ),
        (ToolExecutionError(OperationError("unexpected", "/host/secret")), "shell_executor_error"),
    ],
)
async def test_executor_errors_are_sanitized_without_retry(error: Exception, code: str) -> None:
    executor = FakeShellExecutor()
    executor.error = error
    result = await ExecuteShellTool(executor, permission=grant()).execute(args(), CONTEXT)
    assert result.error is not None and result.error.code == code
    assert "secret" not in repr(result) and len(executor.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_shell_timeout_and_external_cancel(cancel: bool) -> None:
    executor = FakeShellExecutor()
    executor.block = True
    task = asyncio.create_task(
        ExecuteShellTool(executor, permission=grant(), max_timeout_s=0.01).execute(args(), CONTEXT)
    )
    await asyncio.wait_for(executor.started.wait(), 1)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result.error is not None and result.error.code == "shell_timeout"
        assert result_data(result)["outcome_unknown"] is True
    assert executor.stopped.is_set() and len(executor.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed,permitted,forged,code",
    [
        (False, True, False, "tool_not_allowed"),
        (True, False, False, "shell_not_allowed"),
        (True, False, True, "invalid_arguments"),
    ],
)
async def test_dispatcher_allowlist_and_model_cannot_supply_grants(
    allowed: bool,
    permitted: bool,
    forged: bool,
    code: str,
) -> None:
    executor = FakeShellExecutor()
    registry = ToolRegistry()
    registry.register(ExecuteShellTool(executor, permission=grant() if permitted else None))
    arguments: dict[str, object] = dict(args())
    if forged:
        arguments["permission"] = True
    result = await ToolDispatcher(
        registry, AgentConfig("model", allowed_tool_names=("execute_shell",) if allowed else ())
    ).dispatch(
        ToolCall("call", "execute_shell", json.dumps(arguments)),
        REQUEST,
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert result.error is not None and result.error.code == code
    assert executor.requests == []


@pytest.mark.asyncio
async def test_dispatcher_timeout_does_not_retry_or_claim_known_outcome() -> None:
    executor = FakeShellExecutor()
    executor.block = True
    registry = ToolRegistry()
    registry.register(ExecuteShellTool(executor, permission=grant()))
    result = await ToolDispatcher(
        registry, AgentConfig("model", allowed_tool_names=("execute_shell",), tool_timeout_s=0.01)
    ).dispatch(
        call(),
        REQUEST,
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert result.error is not None and result.error.code == "tool_timeout"
    assert "unknown" in result.error.message
    assert len(executor.requests) == 1 and executor.stopped.is_set()


@pytest.mark.asyncio
async def test_agents_applied_before_execution_and_loop_history_is_coherent() -> None:
    workspace = MutationWorkspace()
    workspace.files.update({"AGENTS.md": "ROOT", "sub/AGENTS.md": "LOCAL"})
    executor = FakeShellExecutor()
    registry = ToolRegistry()
    registry.register(ExecuteShellTool(executor, permission=grant()))
    llm = ScriptedLLMClient([calls(call("deferred", "sub")), calls(call("run", "sub")), final()])
    history = FakeHistoryStore()

    def observe(request: ShellRequest) -> None:
        assert len(llm.requests) == 2 and "LOCAL" in repr(llm.requests[1][0])
        assert request.working_directory == "sub"

    executor.on_execute = observe
    agent = CoreAgent(
        config=AgentConfig("model", allowed_tool_names=("execute_shell",)),
        llm_client=llm,
        history_store=history,
        tool_registry=registry,
        instructions_loader=AgentsLoader(workspace),
    )
    assert (await agent.run(REQUEST)).status == AgentStatus.COMPLETED
    assert len(executor.requests) == 1 and len(llm.requests) == 3
    assert "instruction_scope_changed" in repr(history.commits)
    validate_history(history.commits[REQUEST.task_id][1])


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown_outcome", [False, True])
async def test_shell_effects_invalidate_agents_and_skills_before_next_context(
    unknown_outcome: bool,
) -> None:
    workspace = SkillWorkspace()
    workspace.files["AGENTS.md"] = "OLD_AGENTS"
    catalog = SkillsCatalog(workspace, ("skills",))
    executor = FakeShellExecutor()
    writes = ("AGENTS.md", "skills/demo/SKILL.md")
    permission = grant(writes=writes)
    registry = ToolRegistry()
    registry.register(ExecuteShellTool(executor, permission=permission))
    registry.register(LoadSkillTool(catalog))
    llm = ScriptedLLMClient(
        [
            calls(ToolCall("old", "load_skill", '{"name":"demo"}')),
            calls(call("mutate")),
            calls(ToolCall("new", "load_skill", '{"name":"demo"}')),
            final(),
        ]
    )

    def mutate(request: ShellRequest) -> None:
        workspace.files["AGENTS.md"] = "NEW_AGENTS"
        workspace.files["skills/demo/SKILL.md"] = document(
            description="Updated skill", body="NEW_BODY"
        )

    executor.on_execute = mutate
    if unknown_outcome:
        executor.error = TimeoutError("/host/private")
    history = FakeHistoryStore()
    agent = CoreAgent(
        config=AgentConfig("model", allowed_tool_names=("load_skill", "execute_shell")),
        llm_client=llm,
        history_store=history,
        tool_registry=registry,
        skills_catalog=catalog,
        instructions_loader=AgentsLoader(workspace),
    )
    assert (await agent.run(REQUEST)).status == AgentStatus.COMPLETED
    catalog_block = json.loads(llm.requests[2][0][-1].content or "")
    agents_block = json.loads(llm.requests[2][0][-2].content or "")
    assert (
        catalog_block["generation"] == 1
        and catalog_block["skills"][0]["description"] == "Updated skill"
    )
    assert agents_block["sources"][0]["content"] == "NEW_AGENTS"
    assert "NEW_BODY" in repr(llm.requests[3][0])
    assert executor.requests[0][1].write_permission == WorkspaceWritePermission(BINDING, writes)
    assert len(executor.requests) == 1
    validate_history(history.commits[REQUEST.task_id][1])


def test_contract_models_are_immutable_and_reject_false_completion() -> None:
    permission = grant()
    assert permission.write_permission is None
    with pytest.raises(FrozenInstanceError):
        name = "shells"
        setattr(permission, name, ())
    with pytest.raises(ValueError):
        ShellResult("call")
    with pytest.raises(ValueError):
        ShellResult("call", exit_code=True)
    with pytest.raises(ValueError):
        ShellPermission(
            BINDING,
            (ShellType.BASH,),
            (".",),
            WorkspaceWritePermission(replace(BINDING, user_id="other"), ("a.txt",)),
        )
    with pytest.raises(WorkspaceAccessError):
        ExecuteShellTool(
            FakeShellExecutor(),
            permission=replace(permission, binding=replace(BINDING, task_id="other")),
        )


@pytest.mark.asyncio
async def test_loop_cancel_closes_partial_packet_and_never_starts_next_command() -> None:
    executor = FakeShellExecutor()
    executor.block = True
    registry = ToolRegistry()
    registry.register(ExecuteShellTool(executor, permission=grant()))
    llm = ScriptedLLMClient([calls(call("active"), call("not-started"))])
    history = FakeHistoryStore()
    agent = CoreAgent(
        config=AgentConfig("model", allowed_tool_names=("execute_shell",)),
        llm_client=llm,
        history_store=history,
        tool_registry=registry,
    )
    task = asyncio.create_task(agent.run(REQUEST))
    await asyncio.wait_for(executor.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert executor.stopped.is_set() and len(executor.requests) == 1
    delta = history.commits[REQUEST.task_id][1]
    validate_history(delta)
    outputs = [
        json.loads(message.content or "") for message in delta if message.role == MessageRole.TOOL
    ]
    assert [item["error"]["code"] for item in outputs] == ["outcome_unknown", "not_executed"]
    assert history.commits[REQUEST.task_id][2].status == AgentStatus.CANCELLED


@pytest.mark.asyncio
async def test_capability_change_at_checkpoint_prevents_execution() -> None:
    executor = FakeShellExecutor()
    tool = ExecuteShellTool(executor, permission=grant())
    task = asyncio.create_task(tool.execute(args(), CONTEXT))

    def change_capabilities() -> None:
        executor._shells = (ShellType.ZSH,)

    asyncio.get_running_loop().call_soon(change_capabilities)
    result = await task
    assert result.error is not None and result.error.code == "shell_unavailable"
    assert executor.requests == []
