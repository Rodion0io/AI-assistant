from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import FrozenInstanceError, asdict, replace
from datetime import UTC, datetime, timedelta, timezone
from typing import cast

import pytest

from assistant import core
from assistant.core import (
    Agent,
    AgentConfig,
    AgentEvent,
    AgentRequest,
    AgentResult,
    AgentStatus,
    EventKind,
    EventSink,
    FinishReason,
    HistoryConflictError,
    HistoryStore,
    HistoryStoreError,
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    TokenUsage,
    Tool,
    ToolCall,
    ToolContext,
    ToolDefinition,
    ToolResult,
    WorkspaceAccessError,
    WorkspaceBinding,
    WorkspaceExecutor,
)
from tests.core.fakes import (
    FakeEventSink,
    FakeHistoryStore,
    FakeLLMClient,
    FakeReadTool,
    FakeWorkspaceExecutor,
    StubAgent,
)


def request(task_id: str = "task", user_id: str = "alice") -> AgentRequest:
    return AgentRequest(task_id, user_id, "conversation", "hello")


def messages() -> tuple[Message, ...]:
    return (
        Message(MessageRole.USER, "hello"),
        Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("call", "read_file", '{"path":"a"}'),)),
        Message(MessageRole.TOOL, "file content", tool_call_id="call"),
        Message(MessageRole.ASSISTANT, "answer"),
    )


def test_configuration_defaults_and_allowlist() -> None:
    config = AgentConfig("model")
    assert config.max_iterations == 20
    assert config.allowed_tool_names == ()
    assert replace(config, max_iterations=2).max_iterations == 2
    assert config.final_save_timeout_s > 0
    assert config.final_save_timeout_s < config.run_timeout_s
    with pytest.raises(FrozenInstanceError):
        name = "max_iterations"
        setattr(config, name, 99)


@pytest.mark.parametrize(
    "field",
    [
        "max_iterations",
        "max_input_chars",
        "max_context_chars",
        "max_tool_output_chars",
        "max_tool_calls_per_response",
    ],
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_integer_limits(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        values = asdict(AgentConfig("model"))
        values[field] = value
        # Deliberately pass invalid external data to exercise runtime validation.
        cast("Callable[..., AgentConfig]", AgentConfig)(**values)


@pytest.mark.parametrize(
    "field",
    [
        "run_timeout_s",
        "llm_timeout_s",
        "tool_timeout_s",
        "history_timeout_s",
        "final_save_timeout_s",
        "event_timeout_s",
    ],
)
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeouts(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        values = asdict(AgentConfig("model"))
        values[field] = value
        # Deliberately pass invalid external data to exercise runtime validation.
        cast("Callable[..., AgentConfig]", AgentConfig)(**values)


@pytest.mark.parametrize("names", [("",), ("read", "read")])
def test_invalid_allowlist(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        AgentConfig("model", allowed_tool_names=names)


@pytest.mark.parametrize(
    "build",
    [
        lambda: AgentRequest("", "u", "c", "hello"),
        lambda: AgentRequest("t", "u", "c", " "),
        lambda: AgentResult("t", AgentStatus.COMPLETED),
        lambda: AgentResult("t", AgentStatus.FAILED),
        lambda: AgentResult("t", AgentStatus.CANCELLED),
        lambda: ToolResult("call", True),
        lambda: ToolResult("call", False),
        lambda: Message(MessageRole.TOOL, "result"),
        lambda: Message(MessageRole.USER),
        lambda: Message(MessageRole.USER, "hello", tool_call_id="call"),
        lambda: Message(MessageRole.USER, tool_calls=(ToolCall("id", "tool", "{}"),)),
        lambda: Message(
            MessageRole.ASSISTANT,
            tool_calls=(
                ToolCall("id", "tool", "{}"),
                ToolCall("id", "tool", "{}"),
            ),
        ),
        lambda: TokenUsage(input_tokens=-1),
        lambda: LLMResponse(Message(MessageRole.USER, "bad role"), FinishReason.STOP),
    ],
)
def test_invalid_models(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        build()


def test_tool_arguments_are_preserved_even_if_invalid_json() -> None:
    assert ToolCall("call", "tool", "{bad json").arguments_json == "{bad json"
    assert TokenUsage().total_tokens is None
    assert LLMResponse(Message(MessageRole.ASSISTANT, "ok"), FinishReason.STOP).usage is None


def test_error_has_safe_structured_description() -> None:
    description = OperationError("llm_timeout", "Gateway did not respond.", True)
    error = LLMError(description)
    assert error.error == description
    assert str(error) == "llm_timeout: Gateway did not respond."


@pytest.mark.parametrize(
    "timestamp",
    [
        datetime(2026, 1, 1),
        datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=3))),
    ],
)
def test_event_requires_explicit_utc(timestamp: datetime) -> None:
    with pytest.raises(ValueError):
        AgentEvent("task", EventKind.AGENT_STARTED, timestamp)


def test_every_export_is_available() -> None:
    for name in core.__all__:
        assert getattr(core, name) is not None


@pytest.mark.asyncio
async def test_history_commit_is_idempotent_and_isolated() -> None:
    store = FakeHistoryStore()
    history: HistoryStore = store
    req = request()
    result = AgentResult(req.task_id, AgentStatus.COMPLETED, "answer")
    await history.commit_run(req, messages(), result)
    await history.commit_run(req, messages(), result)
    assert await history.load_history("alice", "conversation") == messages()
    assert await history.load_history("bob", "conversation") == ()
    assert await history.load_history("alice", "other-conversation") == ()
    with pytest.raises(HistoryConflictError):
        await history.commit_run(req, messages(), replace(result, text="changed"))
    with pytest.raises(HistoryConflictError):
        await history.commit_run(request(user_id="bob"), messages(), result)
    assert len(store.commits) == 1


@pytest.mark.asyncio
async def test_failed_or_incoherent_commit_does_not_change_history() -> None:
    store = FakeHistoryStore()
    req = request()
    result = AgentResult(req.task_id, AgentStatus.COMPLETED, "answer")
    with pytest.raises(HistoryStoreError):
        await store.commit_run(req, messages()[:2], result)
    store.fail_commit = True
    with pytest.raises(HistoryStoreError):
        await store.commit_run(req, messages(), result)
    assert store.histories == {}
    assert store.commits == {}


@pytest.mark.asyncio
async def test_failure_and_cancellation_can_commit_coherent_history() -> None:
    for status in (AgentStatus.FAILED, AgentStatus.CANCELLED):
        store = FakeHistoryStore()
        req = request()
        result = AgentResult(req.task_id, status, error=OperationError("interrupted", "Stopped."))
        await store.commit_run(req, messages()[:1], result)
        assert store.commits[req.task_id][2].status == status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"user_id": "bob"},
        {"conversation_id": "another"},
        {"task_id": "another"},
    ],
)
async def test_bound_tool_rejects_other_run_before_io(change: dict[str, str]) -> None:
    binding = WorkspaceBinding("task", "alice", "conversation")
    executor = FakeWorkspaceExecutor(binding, {"a": "alice private data"})
    tool: Tool = FakeReadTool(executor)
    context = ToolContext("task", "alice", "conversation", "call")
    with pytest.raises(WorkspaceAccessError):
        await tool.execute({"path": "a"}, replace(context, **change))
    assert executor.read_count == 0
    with pytest.raises(WorkspaceAccessError):
        binding.require_match(replace(request(), **change))


@pytest.mark.asyncio
async def test_separate_workspace_instances_for_separate_users() -> None:
    async def read(user_id: str) -> str | None:
        binding = WorkspaceBinding(f"task-{user_id}", user_id, "conversation")
        concrete = FakeWorkspaceExecutor(binding, {"a": user_id})
        executor: WorkspaceExecutor = concrete
        assert executor.binding == binding
        tool: Tool = FakeReadTool(concrete)
        context = ToolContext(binding.task_id, user_id, "conversation", "call")
        result = await tool.execute({"path": "a"}, context)
        return result.content

    assert list(await asyncio.gather(read("alice"), read("bob"))) == ["alice", "bob"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["../private", "/etc/passwd"])
async def test_executor_test_double_denies_outside_paths(path: str) -> None:
    executor: WorkspaceExecutor = FakeWorkspaceExecutor(
        WorkspaceBinding("task", "alice", "conversation"),
        {},
    )
    with pytest.raises(WorkspaceAccessError):
        await executor.read_file(path)


@pytest.mark.asyncio
async def test_structural_interfaces_accept_test_doubles() -> None:
    response = LLMResponse(Message(MessageRole.ASSISTANT, "answer"), FinishReason.STOP)
    fake = FakeLLMClient(response)
    llm: LLMClient = fake
    assert await llm.complete(messages()[:1], (), model="model") == response
    assert fake.requests[0][2] == "model"
    sink_fake = FakeEventSink()
    sink: EventSink = sink_fake
    event = AgentEvent("task", EventKind.AGENT_STARTED, datetime.now(UTC))
    await sink.emit(event)
    assert sink_fake.events == [event]
    agent: Agent = StubAgent()
    assert (await agent.run(request())).status == AgentStatus.COMPLETED


@pytest.mark.asyncio
async def test_final_save_has_independent_timeout_and_propagates_cancellation() -> None:
    """Contract-only exercise; actual cancellation tests live in test_agent.py."""
    started = asyncio.Event()
    release = asyncio.Event()
    store = FakeHistoryStore()
    req = request()

    async def worker() -> None:
        try:
            started.set()
            await release.wait()
        except asyncio.CancelledError:
            async with asyncio.timeout(AgentConfig("model").final_save_timeout_s):
                result = AgentResult(
                    req.task_id,
                    AgentStatus.CANCELLED,
                    error=OperationError("cancelled", "Run cancelled."),
                )
                await store.commit_run(req, messages()[:1], result)
            raise

    task = asyncio.create_task(worker())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.commits[req.task_id][2].status == AgentStatus.CANCELLED


@pytest.mark.asyncio
async def test_existing_history_survives_failed_next_commit() -> None:
    store = FakeHistoryStore()
    await store.commit_run(
        request(), messages(), AgentResult("task", AgentStatus.COMPLETED, "answer")
    )
    store.fail_commit = True
    with pytest.raises(HistoryStoreError):
        await store.commit_run(
            request("next"),
            messages()[:1],
            AgentResult("next", AgentStatus.COMPLETED, "next answer"),
        )
    assert await store.load_history("alice", "conversation") == messages()
    assert "next" not in store.commits


@pytest.mark.asyncio
async def test_history_rejects_repeated_tool_call_ids_in_another_turn() -> None:
    store = FakeHistoryStore()
    await store.commit_run(
        request(), messages(), AgentResult("task", AgentStatus.COMPLETED, "answer")
    )
    with pytest.raises(HistoryStoreError):
        await store.commit_run(
            request("next"), messages(), AgentResult("next", AgentStatus.COMPLETED, "next answer")
        )
    assert len(store.commits) == 1


@pytest.mark.asyncio
async def test_test_dependencies_copy_nested_json_at_boundary() -> None:
    response = LLMResponse(Message(MessageRole.ASSISTANT, "answer"), FinishReason.STOP)
    llm = FakeLLMClient(response)
    schema: dict[str, core.JsonValue] = {"type": "object"}
    definition = ToolDefinition("tool", "Test tool.", schema)
    await llm.complete(messages()[:1], (definition,), model="model")
    schema["type"] = "string"
    assert llm.requests[0][1][0].input_schema["type"] == "object"


@pytest.mark.asyncio
async def test_expired_deadline_does_not_consume_final_save_budget() -> None:
    store: HistoryStore = FakeHistoryStore()
    req = request()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0):
            await asyncio.Event().wait()
    # Separate scope after the run deadline, not nested inside the expired timeout.
    async with asyncio.timeout(AgentConfig("model").final_save_timeout_s):
        await store.commit_run(
            req,
            messages()[:1],
            AgentResult(
                req.task_id,
                AgentStatus.FAILED,
                error=OperationError("run_timeout", "Deadline reached."),
            ),
        )
    assert await store.load_history("alice", "conversation") == messages()[:1]


@pytest.mark.asyncio
async def test_final_save_timeout_stops_waiting_for_dependency() -> None:
    finished = asyncio.Event()

    async def blocked_save() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0):
            await blocked_save()
    assert finished.is_set()
