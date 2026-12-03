"""Mutation contracts and tools against an in-memory atomic test executor only."""

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace

import pytest

from assistant.core import (
    AgentConfig,
    AgentRequest,
    AgentStatus,
    FileMutationResult,
    FileSnapshot,
    FileWriteMode,
    FinishReason,
    JsonValue,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    TextEdit,
    ToolCall,
    ToolContext,
    ToolExecutionError,
    WorkspaceAccessError,
    WorkspaceWritePermission,
    WritableWorkspaceExecutor,
)
from assistant.core.agent import CoreAgent
from assistant.core.tools import (
    EditFileTool,
    ReadFileTool,
    ToolDispatcher,
    ToolRegistry,
    WriteFileTool,
)
from tests.core.fakes import FakeHistoryStore, ScriptedLLMClient
from tests.core.test_filesystem import MemoryWorkspace

CONTEXT = ToolContext("task", "alice", "conversation", "call")
REQUEST = AgentRequest("task", "alice", "conversation", "edit the authorized file")


def reject(code: str) -> ToolExecutionError:
    return ToolExecutionError(OperationError(code, "/private/host/secret diagnostic"))


class MutationWorkspace(MemoryWorkspace):
    """Test-only atomicity: no awaits between precondition checks and publication.

    This is not a sandbox implementation, nor an algorithm for production CAS.
    """

    def __init__(self) -> None:
        super().__init__()
        self.revisions = dict.fromkeys(self.files, "r0")
        self.serial = 0

    def _existing(self, path: str, revision: str) -> str:
        if path not in self.files:
            raise FileNotFoundError
        if self.revisions[path] != revision:
            raise reject("file_conflict")
        return self.files[path]

    def _publish(self, path: str, content: str, created: bool, maximum: int) -> FileMutationResult:
        size = len(content.encode("utf-8", errors="strict"))
        if size > maximum:
            raise reject("write_limit")
        self.serial += 1
        revision = f"r{self.serial}"
        self.files[path], self.revisions[path] = content, revision
        return FileMutationResult(path, created, revision, size)

    async def read_file_snapshot(self, path: str, *, max_bytes: int) -> FileSnapshot:
        await self._before("snapshot", path)
        content = self._existing(path, self.revisions.get(path, "missing"))
        if len(content.encode("utf-8")) > max_bytes:
            raise reject("file_too_large")
        return FileSnapshot(content, self.revisions[path])

    async def write_file(
        self,
        path: str,
        content: str,
        *,
        mode: FileWriteMode,
        expected_revision: str | None = None,
        max_bytes: int,
    ) -> FileMutationResult:
        await self._before("write", path)
        if mode == FileWriteMode.CREATE:
            if expected_revision is not None:
                raise reject("invalid_arguments")
            if path in self.files:
                raise FileExistsError
        else:
            if expected_revision is None:
                raise reject("invalid_arguments")
            self._existing(path, expected_revision)
        return self._publish(path, content, mode == FileWriteMode.CREATE, max_bytes)

    async def edit_file(
        self,
        path: str,
        edit: TextEdit,
        *,
        expected_revision: str,
        max_bytes: int,
    ) -> FileMutationResult:
        await self._before("edit", path)
        content = self._existing(path, expected_revision)
        start = content.find(edit.old_text)
        if start < 0:
            raise reject("edit_not_found")
        if content.find(edit.old_text, start + 1) >= 0:
            raise reject("edit_ambiguous")
        result = content[:start] + edit.new_text + content[start + len(edit.old_text) :]
        return self._publish(path, result, False, max_bytes)


def permission(workspace: MutationWorkspace) -> WorkspaceWritePermission:
    return WorkspaceWritePermission(workspace.binding, ("a.txt", "new.txt"))


def args(name: str) -> dict[str, JsonValue]:
    if name == "write_file":
        return {
            "path": "a.txt",
            "content": "replacement",
            "mode": "replace",
            "expected_revision": "r0",
        }
    return {"path": "a.txt", "old_text": "file", "new_text": "new", "expected_revision": "r0"}


def mutation_tool(
    name: str, workspace: MutationWorkspace, *, granted: bool = True, max_bytes: int = 128_000
) -> WriteFileTool | EditFileTool:
    cls = WriteFileTool if name == "write_file" else EditFileTool
    return cls(
        workspace, permission=permission(workspace) if granted else None, max_bytes=max_bytes
    )


@pytest.mark.asyncio
async def test_create_and_exclusive_creation() -> None:
    workspace = MutationWorkspace()
    writer = mutation_tool("write_file", workspace)
    arguments: dict[str, JsonValue] = {"path": "new.txt", "content": "new", "mode": "create"}
    result = await writer.execute(arguments, CONTEXT)
    assert result.ok and result.content is not None
    assert json.loads(result.content) == {
        "path": "new.txt",
        "created": True,
        "revision": "r1",
        "bytes_written": 3,
    }
    duplicate = await writer.execute(arguments, CONTEXT)
    assert duplicate.error is not None and duplicate.error.code == "file_exists"
    assert workspace.files["new.txt"] == "new" and workspace.serial == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_replace_and_literal_edit(name: str) -> None:
    workspace = MutationWorkspace()
    result = await mutation_tool(name, workspace).execute(args(name), CONTEXT)
    assert result.ok and result.content is not None
    assert workspace.files["a.txt"] == ("replacement" if name == "write_file" else "new content")
    assert json.loads(result.content)["revision"] == "r1"
    assert len(workspace.operations) == 1  # No read-then-write emulation in Core.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,old,code",
    [
        ("file content", "absent", "edit_not_found"),
        ("file file", "file", "edit_ambiguous"),
        ("aaa", "aa", "edit_ambiguous"),
    ],
)
async def test_edit_matching_errors_leave_file_unchanged(content: str, old: str, code: str) -> None:
    workspace = MutationWorkspace()
    workspace.files["a.txt"] = content
    arguments = args("edit_file") | {"old_text": old}
    result = await mutation_tool("edit_file", workspace).execute(arguments, CONTEXT)
    assert result.error is not None and result.error.code == code
    assert "secret" not in result.error.message
    assert workspace.files["a.txt"] == content and workspace.serial == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_revision_conflict_and_missing_file(name: str) -> None:
    workspace = MutationWorkspace()
    tool = mutation_tool(name, workspace)
    arguments = args(name) | {"expected_revision": "stale"}
    result = await tool.execute(arguments, CONTEXT)
    assert result.error is not None and result.error.code == "file_conflict"
    assert workspace.serial == 0
    workspace.files.pop("a.txt")
    result = await tool.execute(args(name), CONTEXT)
    assert result.error is not None and result.error.code == "file_not_found"
    assert workspace.serial == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_requires_trusted_grant_independently_of_allowlist(name: str) -> None:
    workspace = MutationWorkspace()
    registry = ToolRegistry()
    registry.register(mutation_tool(name, workspace, granted=False))
    result = await ToolDispatcher(
        registry, AgentConfig("model", allowed_tool_names=(name,))
    ).dispatch(
        ToolCall("call", name, json.dumps(args(name))),
        REQUEST,
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert result.error is not None and result.error.code == "write_not_allowed"
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_grant_does_not_bypass_default_allowlist(name: str) -> None:
    workspace = MutationWorkspace()
    registry = ToolRegistry()
    registry.register(mutation_tool(name, workspace))
    result = await ToolDispatcher(registry, AgentConfig("model")).dispatch(
        ToolCall("call", name, json.dumps(args(name))),
        REQUEST,
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert result.error is not None and result.error.code == "tool_not_allowed"
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_grant_is_path_scoped(name: str) -> None:
    workspace = MutationWorkspace()
    result = await mutation_tool(name, workspace).execute(
        args(name) | {"path": "other.txt"}, CONTEXT
    )
    assert result.error is not None and result.error.code == "write_not_allowed"
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
@pytest.mark.parametrize("field", ["task_id", "user_id", "conversation_id"])
async def test_scope_mismatch_prevents_io(name: str, field: str) -> None:
    workspace = MutationWorkspace()
    with pytest.raises(WorkspaceAccessError):
        await mutation_tool(name, workspace).execute(
            args(name), replace(CONTEXT, **{field: "other"})
        )
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_utf8_byte_limit_before_io(name: str) -> None:
    workspace = MutationWorkspace()
    field = "content" if name == "write_file" else "new_text"
    result = await mutation_tool(name, workspace, max_bytes=8).execute(
        args(name) | {field: "🙂🙂🙂"},
        CONTEXT,
    )
    assert result.error is not None and result.error.code == "write_limit"
    assert workspace.operations == []


@pytest.mark.asyncio
async def test_edit_executor_enforces_final_size_atomically() -> None:
    workspace = MutationWorkspace()
    before = workspace.files["a.txt"]
    result = await mutation_tool("edit_file", workspace, max_bytes=12).execute(
        args("edit_file") | {"new_text": "longer"},
        CONTEXT,
    )
    assert result.error is not None and result.error.code == "write_limit"
    assert workspace.files["a.txt"] == before and workspace.serial == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"path": "a.txt", "content": "oops"},
        {"path": "a.txt", "content": "oops", "mode": "replace"},
        {"path": "a.txt", "content": "oops", "mode": "create", "expected_revision": "r0"},
    ],
)
async def test_no_implicit_overwrite(arguments: Mapping[str, JsonValue]) -> None:
    workspace = MutationWorkspace()
    result = await mutation_tool("write_file", workspace).execute(arguments, CONTEXT)
    assert result.error is not None and result.error.code == "invalid_arguments"
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_executor_error_is_sanitized(name: str) -> None:
    workspace = MutationWorkspace()
    workspace.error = RuntimeError("/private/host/secret")
    result = await mutation_tool(name, workspace).execute(args(name), CONTEXT)
    assert result.error is not None and result.error.code == "workspace_error"
    assert "secret" not in result.error.message and workspace.serial == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_timeout_and_cancel_never_retry(name: str, cancel: bool) -> None:
    workspace = MutationWorkspace()
    workspace.block_path = "a.txt"
    registry = ToolRegistry()
    registry.register(mutation_tool(name, workspace))
    dispatcher = ToolDispatcher(
        registry,
        AgentConfig("model", allowed_tool_names=(name,), tool_timeout_s=0.01),
    )
    task = asyncio.create_task(
        dispatcher.dispatch(
            ToolCall("call", name, json.dumps(args(name))),
            REQUEST,
            deadline=asyncio.get_running_loop().time() + 1,
        )
    )
    await asyncio.wait_for(workspace.started.wait(), 1)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result.error is not None and result.error.code == "tool_timeout"
    assert workspace.stopped.is_set() and len(workspace.operations) == 1
    assert workspace.serial == 0


@pytest.mark.asyncio
async def test_revision_snapshot_and_legacy_read_compatibility() -> None:
    workspace = MutationWorkspace()
    assert isinstance(workspace, WritableWorkspaceExecutor)
    reader = ReadFileTool(workspace)
    plain = await reader.execute({"path": "a.txt"}, CONTEXT)
    snapshot = await reader.execute({"path": "a.txt", "include_revision": True}, CONTEXT)
    assert plain.content == "file content"
    assert snapshot.content is not None
    data = json.loads(snapshot.content)
    assert data == {
        "path": "a.txt",
        "content": "file content",
        "revision": "r0",
        "encoding": "utf-8",
    }
    result = await mutation_tool("edit_file", workspace).execute(
        args("edit_file") | {"expected_revision": data["revision"]},
        CONTEXT,
    )
    assert result.ok and workspace.revisions["a.txt"] != data["revision"]
    legacy = MemoryWorkspace()
    result = await ReadFileTool(legacy).execute(
        {"path": "a.txt", "include_revision": True}, CONTEXT
    )
    assert result.error is not None and result.error.code == "snapshot_unsupported"
    assert legacy.operations == []


@pytest.mark.asyncio
async def test_concurrent_cas_has_only_one_winner() -> None:
    workspace = MutationWorkspace()
    writer = mutation_tool("write_file", workspace)
    results = await asyncio.gather(
        writer.execute(args("write_file") | {"content": "first"}, CONTEXT),
        writer.execute(args("write_file") | {"content": "second"}, CONTEXT),
    )
    assert sum(result.ok for result in results) == 1 and workspace.serial == 1
    assert any(
        result.error is not None and result.error.code == "file_conflict" for result in results
    )


@pytest.mark.asyncio
async def test_loop_uses_mutation_tools_without_changes() -> None:
    workspace = MutationWorkspace()
    registry = ToolRegistry()
    registry.register(mutation_tool("write_file", workspace))
    registry.register(mutation_tool("edit_file", workspace))
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                Message(
                    MessageRole.ASSISTANT,
                    tool_calls=(
                        ToolCall(
                            "write",
                            "write_file",
                            json.dumps({"path": "new.txt", "mode": "create", "content": "hi"}),
                        ),
                    ),
                ),
                FinishReason.TOOL_CALLS,
            ),
            LLMResponse(
                Message(
                    MessageRole.ASSISTANT,
                    tool_calls=(
                        ToolCall(
                            "edit",
                            "edit_file",
                            json.dumps(
                                {
                                    "path": "new.txt",
                                    "old_text": "hi",
                                    "new_text": "hello",
                                    "expected_revision": "r1",
                                }
                            ),
                        ),
                    ),
                ),
                FinishReason.TOOL_CALLS,
            ),
            LLMResponse(Message(MessageRole.ASSISTANT, "done"), FinishReason.STOP),
        ]
    )
    history = FakeHistoryStore()
    result = await CoreAgent(
        config=AgentConfig("model", allowed_tool_names=("write_file", "edit_file")),
        llm_client=llm,
        history_store=history,
        tool_registry=registry,
    ).run(REQUEST)
    assert result.status == AgentStatus.COMPLETED and workspace.files["new.txt"] == "hello"
    assert len(workspace.operations) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_model_cannot_supply_permission_as_an_argument(name: str) -> None:
    workspace = MutationWorkspace()
    registry = ToolRegistry()
    registry.register(mutation_tool(name, workspace, granted=False))
    arguments = args(name) | {"permission": True}
    result = await ToolDispatcher(
        registry, AgentConfig("model", allowed_tool_names=(name,))
    ).dispatch(
        ToolCall("call", name, json.dumps(arguments)),
        REQUEST,
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert result.error is not None and result.error.code == "invalid_arguments"
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
@pytest.mark.parametrize("path", ["../escape", "/host/file", "C:/file", "sub/../file"])
async def test_mutation_paths_rejected_before_io(name: str, path: str) -> None:
    workspace = MutationWorkspace()
    result = await mutation_tool(name, workspace).execute(args(name) | {"path": path}, CONTEXT)
    assert result.error is not None and result.error.code == "invalid_path"
    assert workspace.operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_executor_rebinding_prevents_mutation(name: str) -> None:
    workspace = MutationWorkspace()
    tool = mutation_tool(name, workspace)
    workspace._binding = replace(workspace.binding, user_id="other")
    with pytest.raises(WorkspaceAccessError):
        await tool.execute(args(name), CONTEXT)
    assert workspace.operations == []


def test_permission_cannot_be_reused_for_another_run() -> None:
    workspace = MutationWorkspace()
    grant = permission(workspace)
    workspace._binding = replace(workspace.binding, task_id="other")
    with pytest.raises(WorkspaceAccessError):
        WriteFileTool(workspace, permission=grant)


@pytest.mark.asyncio
async def test_edit_whitespace_and_empty_replacement_are_literal() -> None:
    workspace = MutationWorkspace()
    result = await mutation_tool("edit_file", workspace).execute(
        args("edit_file") | {"old_text": " ", "new_text": ""},
        CONTEXT,
    )
    assert result.ok and workspace.files["a.txt"] == "filecontent"


@pytest.mark.asyncio
async def test_snapshot_output_budget_and_snapshot_byte_limit() -> None:
    workspace = MutationWorkspace()
    result = await ReadFileTool(workspace, max_output_chars=12).execute(
        {"path": "a.txt", "include_revision": True},
        CONTEXT,
    )
    assert result.error is not None and result.error.code == "tool_output_limit"
    workspace.files["a.txt"] = "🙂" * 4
    result = await ReadFileTool(workspace).execute(
        {"path": "a.txt", "include_revision": True, "max_chars": 3},
        CONTEXT,
    )
    assert result.error is not None and result.error.code == "file_too_large"


@pytest.mark.asyncio
async def test_cancel_after_publication_leaves_unknown_outcome_without_retry() -> None:
    class PublishThenWait(MutationWorkspace):
        async def write_file(
            self,
            path: str,
            content: str,
            *,
            mode: FileWriteMode,
            expected_revision: str | None = None,
            max_bytes: int,
        ) -> FileMutationResult:
            result = await super().write_file(
                path,
                content,
                mode=mode,
                expected_revision=expected_revision,
                max_bytes=max_bytes,
            )
            self.started.set()
            await asyncio.Event().wait()
            return result

    workspace = PublishThenWait()
    task = asyncio.create_task(
        mutation_tool("write_file", workspace).execute(args("write_file"), CONTEXT)
    )
    await asyncio.wait_for(workspace.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert workspace.files["a.txt"] == "replacement"
    assert len(workspace.operations) == 1 and workspace.serial == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["write_file", "edit_file"])
async def test_invalid_executor_result_is_not_success_and_has_no_raw_diagnostics(name: str) -> None:
    class BadResult(MutationWorkspace):
        def _publish(
            self,
            path: str,
            content: str,
            created: bool,
            maximum: int,
        ) -> FileMutationResult:
            super()._publish(path, content, created, maximum)
            return FileMutationResult("/private/host/secret", created, "r1", 1)

    workspace = BadResult()
    result = await mutation_tool(name, workspace).execute(args(name), CONTEXT)
    assert result.error is not None and result.error.code == "executor_protocol_error"
    assert "secret" not in result.error.message
    assert workspace.serial == 1 and len(workspace.operations) == 1


def test_contract_models_are_immutable_and_extension_preserves_read_only_executor() -> None:
    from dataclasses import FrozenInstanceError

    from assistant.core import WorkspaceExecutor

    workspace = MutationWorkspace()
    readable: WorkspaceExecutor = MemoryWorkspace()
    writable: WritableWorkspaceExecutor = workspace
    assert readable.binding == writable.binding
    assert not isinstance(readable, WritableWorkspaceExecutor)
    snapshot = FileSnapshot("text", "r0")
    with pytest.raises(FrozenInstanceError):
        field_name = "revision"
        setattr(snapshot, field_name, "forged")
    grant = permission(workspace)
    with pytest.raises(FrozenInstanceError):
        field_name = "paths"
        setattr(grant, field_name, ("other.txt",))
    with pytest.raises(ValueError):
        TextEdit("", "replacement")
    with pytest.raises(ValueError):
        FileMutationResult("a.txt", False, "r1", -1)
