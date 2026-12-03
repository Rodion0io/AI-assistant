"""Explicit in-memory test doubles, not Harness or production implementations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import PurePosixPath

from assistant.core import (
    AgentEvent,
    AgentRequest,
    AgentResult,
    AgentStatus,
    FileEntry,
    HistoryConflictError,
    HistoryStoreError,
    JsonValue,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolResult,
    WorkspaceAccessError,
    WorkspaceBinding,
)


def require_coherent(messages: Sequence[Message]) -> None:
    """Test persistence precondition; production loop will ensure this invariant."""
    pending: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if message.role == MessageRole.TOOL:
            if not pending or message.tool_call_id != pending.pop(0):
                raise HistoryStoreError(OperationError("invalid_history", "Unmatched tool result."))
        else:
            if pending:
                raise HistoryStoreError(OperationError("invalid_history", "Missing tool result."))
            for call in message.tool_calls:
                if call.id in seen:
                    raise HistoryStoreError(
                        OperationError("invalid_history", "Duplicate tool call.")
                    )
                seen.add(call.id)
                pending.append(call.id)
    if pending:
        raise HistoryStoreError(OperationError("invalid_history", "Incomplete tool calls."))


class FakeHistoryStore:
    def __init__(self) -> None:
        self.histories: dict[tuple[str, str], tuple[Message, ...]] = {}
        self.commits: dict[str, tuple[AgentRequest, tuple[Message, ...], AgentResult]] = {}
        self.fail_commit = False

    async def load_history(self, user_id: str, conversation_id: str) -> Sequence[Message]:
        return deepcopy(self.histories.get((user_id, conversation_id), ()))

    async def commit_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
    ) -> None:
        if result.task_id != request.task_id:
            raise HistoryStoreError(
                OperationError("task_mismatch", "Result belongs to another task.")
            )
        require_coherent(messages)
        commit = deepcopy((request, tuple(messages), result))
        if request.task_id in self.commits:
            if self.commits[request.task_id] != commit:
                raise HistoryConflictError(
                    OperationError("history_conflict", "Task already committed.")
                )
            return
        if self.fail_commit:
            raise HistoryStoreError(OperationError("history_unavailable", "Commit unavailable."))
        key = (request.user_id, request.conversation_id)
        combined = self.histories.get(key, ()) + commit[1]
        require_coherent(combined)
        self.histories[key] = combined
        self.commits[request.task_id] = commit


class FakeLLMClient:
    def __init__(self, response: LLMResponse) -> None:
        self.response = response
        self.requests: list[tuple[tuple[Message, ...], tuple[ToolDefinition, ...], str]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
    ) -> LLMResponse:
        self.requests.append(deepcopy((tuple(messages), tuple(tools), model)))
        return deepcopy(self.response)


class FakeWorkspaceExecutor:
    def __init__(self, binding: WorkspaceBinding, files: dict[str, str]) -> None:
        self._binding = binding
        self.files = dict(files)
        self.read_count = 0

    @property
    def binding(self) -> WorkspaceBinding:
        return self._binding

    def _check_path(self, path: str) -> None:
        if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
            raise WorkspaceAccessError(OperationError("path_denied", "Path is outside workspace."))

    async def read_file(self, path: str) -> str:
        self._check_path(path)
        self.read_count += 1
        return self.files[path]

    async def list_directory(self, path: str) -> Sequence[FileEntry]:
        self._check_path(path)
        return ()


class FakeReadTool:
    """Demonstrates required binding check before any executor operation."""

    def __init__(self, executor: FakeWorkspaceExecutor) -> None:
        self.executor = executor

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "read_file",
            "Read a workspace file.",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        )

    @property
    def workspace_binding(self) -> WorkspaceBinding:
        return self.executor.binding

    async def execute(
        self,
        arguments: Mapping[str, JsonValue],
        context: ToolContext,
    ) -> ToolResult:
        self.workspace_binding.require_match(context)
        path = arguments["path"]
        if not isinstance(path, str):
            raise ValueError("test double expects already validated path")
        content = await self.executor.read_file(path)
        return ToolResult(context.tool_call_id, True, content)


class FakeEventSink:
    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    async def emit(self, event: AgentEvent) -> None:
        self.events.append(deepcopy(event))


class StubAgent:
    """Predictable transport stub; deliberately contains no Agent Loop."""

    async def run(self, request: AgentRequest) -> AgentResult:
        return AgentResult(request.task_id, AgentStatus.COMPLETED, "stub response")


class FakeTool:
    """Tool double with only in-memory effects and an optional test coroutine."""

    def __init__(self, name: str = "echo", *, binding: WorkspaceBinding | None = None) -> None:
        self.name = name
        self.schema: dict[str, JsonValue] = {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        }
        self.binding = binding
        self.calls: list[tuple[dict[str, JsonValue], ToolContext]] = []
        self.handler: (
            Callable[[Mapping[str, JsonValue], ToolContext], Awaitable[ToolResult]] | None
        ) = None

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(self.name, "In-memory test tool.", self.schema)

    @property
    def workspace_binding(self) -> WorkspaceBinding | None:
        return self.binding

    async def execute(
        self,
        arguments: Mapping[str, JsonValue],
        context: ToolContext,
    ) -> ToolResult:
        if self.binding is not None:
            self.binding.require_match(context)
        self.calls.append((deepcopy(dict(arguments)), context))
        if self.handler is not None:
            return await self.handler(arguments, context)
        return ToolResult(context.tool_call_id, True, str(arguments["text"]))


class ScriptedLLMClient(FakeLLMClient):
    """One deterministic response per model request; no real service involved."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        if not responses:
            raise ValueError("a test script requires at least one response")
        super().__init__(responses[0])
        self.responses = tuple(responses)

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
    ) -> LLMResponse:
        index = len(self.requests)
        if index >= len(self.responses):
            raise AssertionError("LLM test script exhausted")
        self.response = self.responses[index]
        return await super().complete(messages, tools, model=model)
