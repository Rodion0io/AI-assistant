"""Approved Core v0.1 contracts; no infrastructure or agent-loop implementation.

Frozen dataclasses protect attributes, not nested JSON containers. Producers and
consumers copy JSON at boundaries. Protocols are structural typing contracts;
they do not enforce sandbox isolation, allowlists or persistence at runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from math import isfinite
from typing import Protocol, runtime_checkable

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class AgentStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FinishReason(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class FileKind(StrEnum):
    FILE = "file"
    DIRECTORY = "directory"
    SYMLINK = "symlink"


class EventKind(StrEnum):
    CONTEXT_COMPACTED = "context.compacted"
    AGENT_STARTED = "agent.started"
    LLM_REQUESTED = "llm.requested"
    LLM_COMPLETED = "llm.completed"
    TOOL_STARTED = "tool.started"
    TOOL_COMPLETED = "tool.completed"
    AGENT_COMPLETED = "agent.completed"
    AGENT_FAILED = "agent.failed"
    AGENT_CANCELLED = "agent.cancelled"


def _nonempty(**values: str) -> None:
    for name, value in values.items():
        if not value.strip():
            raise ValueError(f"{name} must not be blank")


@dataclass(frozen=True, slots=True)
class OperationError:
    """Safe public error; retryable is advisory, never an instruction to retry."""

    code: str
    message: str
    retryable: bool = False

    def __post_init__(self) -> None:
        _nonempty(code=self.code, message=self.message)


class DependencyError(Exception):
    """Dependency failure carrying a sanitized description, never raw credentials."""

    def __init__(self, error: OperationError) -> None:
        self.error = error
        super().__init__(f"{error.code}: {error.message}")


class LLMError(DependencyError):
    """Normalized gateway failure, including operation timeout or protocol error."""


class HistoryStoreError(DependencyError):
    """History load/commit failure; successful persistence cannot be assumed."""


class HistoryConflictError(HistoryStoreError):
    """A task was already committed with different input, messages or result."""


class ToolExecutionError(DependencyError):
    """Expected tool or executor failure; may become an error tool result."""


class WorkspaceAccessError(ToolExecutionError):
    """Caller identity does not match the executor/tool binding, or path is denied."""


@dataclass(frozen=True, slots=True)
class AgentRequest:
    task_id: str
    user_id: str
    conversation_id: str
    text: str
    target_directory: str = "."

    def __post_init__(self) -> None:
        _nonempty(task_id=self.task_id, user_id=self.user_id, conversation_id=self.conversation_id)
        _nonempty(text=self.text)


@dataclass(frozen=True, slots=True)
class AgentResult:
    task_id: str
    status: AgentStatus
    text: str | None = None
    error: OperationError | None = None

    def __post_init__(self) -> None:
        _nonempty(task_id=self.task_id)
        if self.status == AgentStatus.COMPLETED:
            if self.error is not None or self.text is None:
                raise ValueError("completed result requires text and no error")
        elif self.error is None:
            raise ValueError("failed/cancelled result requires an error")


@dataclass(frozen=True, slots=True)
class ContextConfig:
    """Trusted model budget; no model limits are inferred from model identifiers."""

    context_window_tokens: int
    response_tokens: int
    summary_tokens: int = 512
    safety_tokens: int = 128
    compaction_threshold: float = 0.8
    max_compaction_attempts: int = 3
    preserve_recent_turns: int = 1

    def __post_init__(self) -> None:
        for name in (
            "context_window_tokens",
            "response_tokens",
            "summary_tokens",
            "max_compaction_attempts",
            "preserve_recent_turns",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.safety_tokens, bool)
            or not isinstance(self.safety_tokens, int)
            or self.safety_tokens < 0
        ):
            raise ValueError("safety_tokens must be a nonnegative integer")
        if (
            isinstance(self.compaction_threshold, bool)
            or not isinstance(self.compaction_threshold, (int, float))
            or not 0 < self.compaction_threshold <= 1
        ):
            raise ValueError("compaction_threshold must be in (0, 1]")
        if (
            self.context_window_tokens
            <= max(self.response_tokens, self.summary_tokens) + self.safety_tokens
        ):
            raise ValueError("output reserves leave no input budget")

    @property
    def input_budget(self) -> int:
        return self.context_window_tokens - self.response_tokens - self.safety_tokens


@dataclass(frozen=True, slots=True)
class TokenEstimate:
    tokens: int
    method: str

    def __post_init__(self) -> None:
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or self.tokens < 0:
            raise ValueError("tokens must be a nonnegative integer")
        _nonempty(method=self.method)


@dataclass(frozen=True, slots=True)
class AgentConfig:
    model: str
    instructions: str = ""
    max_iterations: int = 20
    run_timeout_s: float = 120.0
    llm_timeout_s: float = 30.0
    tool_timeout_s: float = 30.0
    history_timeout_s: float = 10.0
    final_save_timeout_s: float = 5.0
    event_timeout_s: float = 1.0
    max_input_chars: int = 100_000
    max_context_chars: int = 1_000_000
    max_tool_output_chars: int = 100_000
    max_tool_calls_per_response: int = 16
    allowed_tool_names: tuple[str, ...] = ()
    context: ContextConfig | None = None

    def __post_init__(self) -> None:
        _nonempty(model=self.model)
        if self.context is not None and not isinstance(self.context, ContextConfig):
            raise ValueError("context must be ContextConfig or None")
        for name in (
            "max_iterations",
            "max_input_chars",
            "max_context_chars",
            "max_tool_output_chars",
            "max_tool_calls_per_response",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "run_timeout_s",
            "llm_timeout_s",
            "tool_timeout_s",
            "history_timeout_s",
            "final_save_timeout_s",
            "event_timeout_s",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive timeout")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive timeout")
        if not isinstance(self.allowed_tool_names, tuple):
            raise ValueError("allowed_tool_names must be a tuple")
        for name in self.allowed_tool_names:
            _nonempty(tool_name=name)
        if len(set(self.allowed_tool_names)) != len(self.allowed_tool_names):
            raise ValueError("allowed_tool_names must be unique")


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments_json: str

    def __post_init__(self) -> None:
        _nonempty(id=self.id, name=self.name)
        # Invalid JSON is preserved for the dispatcher to report to the model.


@dataclass(frozen=True, slots=True)
class Message:
    role: MessageRole
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool_calls, tuple):
            raise ValueError("tool_calls must be a tuple")
        if self.tool_calls and self.role != MessageRole.ASSISTANT:
            raise ValueError("only assistant messages may contain tool calls")
        if self.role == MessageRole.TOOL:
            if self.tool_call_id is None or not self.tool_call_id.strip():
                raise ValueError("tool message requires tool_call_id")
        elif self.tool_call_id is not None:
            raise ValueError("only tool messages may contain tool_call_id")
        if self.content is None and not self.tool_calls:
            raise ValueError("message requires content or tool calls")
        if len({call.id for call in self.tool_calls}) != len(self.tool_calls):
            raise ValueError("tool call IDs must be unique within a message")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        _nonempty(name=self.name, description=self.description)


@dataclass(frozen=True, slots=True)
class ToolContext:
    task_id: str
    user_id: str
    conversation_id: str
    tool_call_id: str

    def __post_init__(self) -> None:
        _nonempty(
            task_id=self.task_id,
            user_id=self.user_id,
            conversation_id=self.conversation_id,
            tool_call_id=self.tool_call_id,
        )


@dataclass(frozen=True, slots=True)
class WorkspaceBinding:
    """Immutable per-run binding assigned by Harness, never by model arguments."""

    task_id: str
    user_id: str
    conversation_id: str

    def __post_init__(self) -> None:
        _nonempty(task_id=self.task_id, user_id=self.user_id, conversation_id=self.conversation_id)

    def require_match(self, scope: AgentRequest | ToolContext) -> None:
        if (self.task_id, self.user_id, self.conversation_id) != (
            scope.task_id,
            scope.user_id,
            scope.conversation_id,
        ):
            raise WorkspaceAccessError(
                OperationError(
                    "workspace_scope_mismatch", "Workspace is not available in this run."
                )
            )


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool_call_id: str
    ok: bool
    content: str | None = None
    error: OperationError | None = None

    def __post_init__(self) -> None:
        _nonempty(tool_call_id=self.tool_call_id)
        if self.ok:
            if self.error is not None or self.content is None:
                raise ValueError("successful tool result requires content and no error")
        elif self.error is None:
            raise ValueError("failed tool result requires an error")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    message: Message
    finish_reason: FinishReason
    usage: TokenUsage | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        if self.message.role != MessageRole.ASSISTANT:
            raise ValueError("LLM response requires an assistant message")
        # finish_reason/message consistency is checked by the future Agent Loop.


@dataclass(frozen=True, slots=True)
class AgentEvent:
    task_id: str
    kind: EventKind
    timestamp: datetime
    payload: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(task_id=self.task_id)
        offset = self.timestamp.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            raise ValueError("event timestamp must have an explicit UTC timezone")


@dataclass(frozen=True, slots=True)
class FileEntry:
    name: str
    path: str
    kind: FileKind

    def __post_init__(self) -> None:
        _nonempty(name=self.name, path=self.path)


class FileWriteMode(StrEnum):
    CREATE = "create"
    REPLACE = "replace"


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    content: str
    revision: str
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        _nonempty(revision=self.revision)
        if not isinstance(self.content, str) or self.encoding != "utf-8":
            raise ValueError("snapshot must contain UTF-8 text")


@dataclass(frozen=True, slots=True)
class TextEdit:
    old_text: str
    new_text: str

    def __post_init__(self) -> None:
        if not isinstance(self.old_text, str) or not self.old_text:
            raise ValueError("old_text must be a nonempty string")
        if not isinstance(self.new_text, str):
            raise ValueError("new_text must be a string")


@dataclass(frozen=True, slots=True)
class FileMutationResult:
    path: str
    created: bool
    revision: str
    bytes_written: int

    def __post_init__(self) -> None:
        _nonempty(path=self.path, revision=self.revision)
        if not isinstance(self.created, bool):
            raise ValueError("created must be boolean")
        if (
            isinstance(self.bytes_written, bool)
            or not isinstance(self.bytes_written, int)
            or self.bytes_written < 0
        ):
            raise ValueError("bytes_written must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class WorkspaceWritePermission:
    """Trusted per-run grant for exact canonical relative paths, never model input.

    The composition root authenticates and authorizes before constructing this
    grant. It is not a cryptographic capability or a substitute for executor ACLs.
    """

    binding: WorkspaceBinding
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.binding, WorkspaceBinding) or not isinstance(self.paths, tuple):
            raise ValueError("permission requires a binding and an immutable tuple of paths")
        for path in self.paths:
            _nonempty(path=path)


class ShellType(StrEnum):
    """Protocol identities, not claims of installed or validated OS adapters."""

    BASH = "bash"
    POWERSHELL = "pwsh"
    ZSH = "zsh"


@dataclass(frozen=True, slots=True)
class ShellPermission:
    """Trusted per-run execution grant; cwd is not a filesystem access boundary.

    Harness separately enforces workspace read ACLs, exact write paths from the
    nested grant, process/resource isolation and default-denied network access.
    This Python object is not proof of authorization across a service boundary.
    """

    binding: WorkspaceBinding
    shells: tuple[ShellType, ...]
    working_directories: tuple[str, ...]
    write_permission: WorkspaceWritePermission | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.binding, WorkspaceBinding):
            raise ValueError("shell permission requires a WorkspaceBinding")
        if (
            not isinstance(self.shells, tuple)
            or any(not isinstance(shell, ShellType) for shell in self.shells)
            or len(set(self.shells)) != len(self.shells)
        ):
            raise ValueError("shells must be an immutable tuple of unique ShellType values")
        if not isinstance(self.working_directories, tuple) or any(
            not isinstance(path, str) or not path.strip() for path in self.working_directories
        ):
            raise ValueError("working_directories must be an immutable tuple of nonempty paths")
        if self.write_permission is not None and (
            not isinstance(self.write_permission, WorkspaceWritePermission)
            or self.write_permission.binding != self.binding
        ):
            raise ValueError("workspace write grant must belong to the same run")


@dataclass(frozen=True, slots=True)
class ShellRequest:
    binding: WorkspaceBinding
    tool_call_id: str
    command: str
    shell: ShellType
    working_directory: str = "."
    timeout_s: float = 30
    max_output_chars: int = 32_000

    def __post_init__(self) -> None:
        if not isinstance(self.binding, WorkspaceBinding) or not isinstance(self.shell, ShellType):
            raise ValueError("shell request requires binding and ShellType")
        if (
            not all(
                isinstance(value, str) and value.strip()
                for value in (
                    self.tool_call_id,
                    self.command,
                    self.working_directory,
                )
            )
            or "\x00" in self.command
        ):
            raise ValueError("shell request fields must be nonempty text without command NUL")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or (not isfinite(self.timeout_s) or self.timeout_s <= 0)
        ):
            raise ValueError("shell timeout must be finite and positive")
        if (
            isinstance(self.max_output_chars, bool)
            or not isinstance(self.max_output_chars, int)
            or (self.max_output_chars < 1)
        ):
            raise ValueError("shell output limit must be a positive integer")


@dataclass(frozen=True, slots=True)
class ShellResult:
    tool_call_id: str
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    output_truncated: bool = False
    outcome_unknown: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.tool_call_id, str) or not self.tool_call_id.strip():
            raise ValueError("shell result requires a tool call ID")
        if not isinstance(self.stdout, str) or not isinstance(self.stderr, str):
            raise ValueError("shell output must be text")
        if self.exit_code is not None and (
            isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int)
        ):
            raise ValueError("exit_code must be an integer or None")
        if any(
            not isinstance(value, bool)
            for value in (
                self.timed_out,
                self.output_truncated,
                self.outcome_unknown,
            )
        ):
            raise ValueError("shell result flags must be booleans")
        if self.exit_code is None and not (self.timed_out or self.outcome_unknown):
            raise ValueError("missing exit code requires a timeout or unknown outcome")


class Agent(Protocol):
    async def run(self, request: AgentRequest) -> AgentResult:
        """Return terminal result; propagate external asyncio.CancelledError."""
        ...


class LLMClient(Protocol):
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
    ) -> LLMResponse:
        """One non-streaming gateway request, no tools executed and no retries."""
        ...


class HistoryStore(Protocol):
    async def load_history(self, user_id: str, conversation_id: str) -> Sequence[Message]:
        """Return a detached, coherent history, scoped to both identifiers."""
        ...

    async def commit_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
    ) -> None:
        """Atomically append new messages and terminal result, keyed by task_id.

        Identical retries are no-ops; different content raises HistoryConflictError.
        A failure must not partially append messages. Does not authorize agent replay.
        """
        ...


@dataclass(frozen=True, slots=True)
class ContextSummary:
    user_id: str
    conversation_id: str
    end: int
    source_checksum: str
    content: str

    def __post_init__(self) -> None:
        _nonempty(user_id=self.user_id, conversation_id=self.conversation_id, content=self.content)
        if isinstance(self.end, bool) or not isinstance(self.end, int) or self.end <= 0:
            raise ValueError("summary end must be a positive exclusive index")
        if len(self.source_checksum) != 64 or any(
            c not in "0123456789abcdef" for c in self.source_checksum
        ):
            raise ValueError("source_checksum must be lowercase SHA-256")


@dataclass(frozen=True, slots=True)
class HistorySnapshot:
    messages: tuple[Message, ...]
    revision: str
    summary: ContextSummary | None = None

    def __post_init__(self) -> None:
        _nonempty(revision=self.revision)
        if not isinstance(self.messages, tuple):
            raise ValueError("snapshot messages must be a detached tuple")


class TokenCounter(Protocol):
    def count(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition], *, model: str
    ) -> TokenEstimate: ...


@runtime_checkable
class TokenLimitedLLMClient(LLMClient, Protocol):
    async def complete_with_budget(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int,
    ) -> LLMResponse:
        """One gateway call with a mandatory output cap; no retries."""
        ...


@runtime_checkable
class CompactingHistoryStore(HistoryStore, Protocol):
    async def load_context_snapshot(self, user_id: str, conversation_id: str) -> HistorySnapshot:
        """Atomically read original history, opaque revision and separate summary."""
        ...

    async def commit_compacted_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
        *,
        expected_revision: str,
        summary_update: ContextSummary | None,
    ) -> None:
        """Atomic append/result/summary CAS. None preserves the previous summary.

        Check an existing task_id's full payload BEFORE the revision: identical
        successful retries succeed, different payloads conflict, regardless of CAS.
        New tasks require matching revision. Failure publishes nothing. Original
        messages are never replaced. Authorize owner and verify summary prefix.
        """
        ...


class Tool(Protocol):
    @property
    def definition(self) -> ToolDefinition: ...

    @property
    def workspace_binding(self) -> WorkspaceBinding | None:
        """Per-run binding for workspace tools; None only for workspace-free tools."""
        ...

    async def execute(
        self,
        arguments: Mapping[str, JsonValue],
        context: ToolContext,
    ) -> ToolResult:
        """Use validated arguments; bound tools check identity before workspace I/O."""
        ...


@runtime_checkable
class InstructionScopedTool(Tool, Protocol):
    def instruction_directory(self, arguments: Mapping[str, JsonValue]) -> str:
        """Return workspace-relative instruction scope without I/O, after validation.

        File operations return the parent, directory operations their target,
        shell operations their initial working directory.
        This method does not grant permissions or change path resolution.
        """
        ...


class WorkspaceExecutor(Protocol):
    @property
    def binding(self) -> WorkspaceBinding:
        """Immutable binding; executor and its tools live for exactly one run."""
        ...

    async def read_file(self, path: str) -> str:
        """Read inside the bound workspace; enforce paths, symlinks and size limits."""
        ...

    async def list_directory(self, path: str) -> Sequence[FileEntry]:
        """List inside the bound workspace; never expose host paths."""
        ...


@runtime_checkable
class WritableWorkspaceExecutor(WorkspaceExecutor, Protocol):
    """Optional additive extension; read-only implementations remain compatible.

    Harness enforces workspace isolation, permissions, strict UTF-8 and limits.
    Revisions identify coherent snapshots and change on every publication (no ABA).
    All mutation preconditions and publication are one atomic operation. Never
    implement edit as an unprotected read followed by a write. No automatic retry.
    """

    async def read_file_snapshot(self, path: str, *, max_bytes: int) -> FileSnapshot:
        """Return coherent content/revision, rejecting oversized or non-UTF-8 data."""
        ...

    async def write_file(
        self,
        path: str,
        content: str,
        *,
        mode: FileWriteMode,
        expected_revision: str | None = None,
        max_bytes: int,
    ) -> FileMutationResult:
        """CREATE requires absence and no revision; REPLACE requires existence/CAS.

        Enforce max_bytes before publication; do not create parents implicitly.
        Conflicts raise ToolExecutionError(file_conflict), leaving the file intact.
        Cancellation after publication may leave an unknown outcome to the caller.
        """
        ...

    async def edit_file(
        self,
        path: str,
        edit: TextEdit,
        *,
        expected_revision: str,
        max_bytes: int,
    ) -> FileMutationResult:
        """Atomically require existence/revision and exactly one literal match.

        Count overlapping matches too. Reject missing/ambiguous matches, then
        apply once, checking resulting UTF-8 bytes before a single publication.
        Preserve newlines; never perform fuzzy matching or expose intermediate data.
        """
        ...


class ShellExecutor(Protocol):
    @property
    def binding(self) -> WorkspaceBinding:
        """Immutable per-run identity; never reuse an executor across runs/users."""
        ...

    @property
    def available_shells(self) -> tuple[ShellType, ...]:
        """Pure immutable capability metadata verified by Harness, no discovery I/O.

        POWERSHELL means PowerShell 7 or later. Unsupported adapters must not be
        advertised; an enum value alone does not establish OS compatibility.
        """
        ...

    async def execute(
        self,
        request: ShellRequest,
        *,
        permission: ShellPermission,
    ) -> ShellResult:
        """Execute exactly once, exclusively inside the isolated Harness workspace.

        Recheck binding, authorization, cwd and all ACLs independently. Enforce
        timeout, bounded output capture and stop/reap descendants on cancellation;
        propagate CancelledError. Never run on the host or retry/fallback. An
        unavailable isolation/permission mechanism must fail closed. No write
        grant means read-only workspace; a grant does not authorize other paths,
        ancestor replacement, symlink/hardlink escapes, host resources or network.
        Sanitize infrastructure exceptions; outputs are untrusted program data.
        """
        ...


class EventSink(Protocol):
    async def emit(self, event: AgentEvent) -> None:
        """Export safe metadata; caller bounds waiting and isolates exporter failures."""
        ...
