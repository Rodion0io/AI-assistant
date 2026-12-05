"""Text-loop tests: real CoreAgent with explicit offline dependencies."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from typing import cast

import pytest

from assistant.core import (
    Agent,
    AgentConfig,
    AgentEvent,
    AgentRequest,
    AgentResult,
    AgentStatus,
    EventKind,
    FinishReason,
    HistoryStoreError,
    LLMError,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from assistant.core.agent import CoreAgent
from tests.core.fakes import FakeEventSink, FakeHistoryStore, FakeLLMClient


class ControlledHistory(FakeHistoryStore):
    """Faults and gates for exercising timeout/acknowledgement boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.loads: list[tuple[str, str]] = []
        self.load_started = asyncio.Event()
        self.load_release: asyncio.Event | None = None
        self.load_error: Exception | None = None
        self.loaded_override: Sequence[Message] | None = None
        self.commit_started = asyncio.Event()
        self.attempts: list[tuple[AgentRequest, tuple[Message, ...], AgentResult]] = []
        self.blocked_commits: set[int] = set()
        self.commit_release = asyncio.Event()
        self.write_before_wait = False
        self.active_commits = 0

    async def load_history(self, user_id: str, conversation_id: str) -> Sequence[Message]:
        self.loads.append((user_id, conversation_id))
        self.load_started.set()
        if self.load_release is not None:
            await self.load_release.wait()
        if self.load_error is not None:
            raise self.load_error
        if self.loaded_override is not None:
            return deepcopy(self.loaded_override)
        return await super().load_history(user_id, conversation_id)

    async def commit_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
    ) -> None:
        self.attempts.append(deepcopy((request, tuple(messages), result)))
        self.active_commits += 1
        try:
            if self.write_before_wait:
                await super().commit_run(request, messages, result)
            self.commit_started.set()
            if len(self.attempts) in self.blocked_commits:
                await self.commit_release.wait()
            if not self.write_before_wait:
                await super().commit_run(request, messages, result)
        finally:
            self.active_commits -= 1


class ControlledLLM(FakeLLMClient):
    def __init__(self, response: LLMResponse | None = None) -> None:
        super().__init__(response if response is not None else final_response())
        self.started = asyncio.Event()
        self.both_started = asyncio.Event()
        self.release: asyncio.Event | None = None
        self.error: Exception | None = None
        self.active = 0

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
    ) -> LLMResponse:
        response = await super().complete(messages, tools, model=model)
        self.active += 1
        self.started.set()
        if len(self.requests) == 2:
            self.both_started.set()
        try:
            if self.release is not None:
                await self.release.wait()
            if self.error is not None:
                raise self.error
            return response
        finally:
            self.active -= 1


class ControlledSink(FakeEventSink):
    def __init__(self, *, block: bool = False, fail: bool = False) -> None:
        super().__init__()
        self.block = block
        self.fail = fail
        self.active = 0
        self.started = asyncio.Event()

    async def emit(self, event: AgentEvent) -> None:
        self.started.set()
        self.active += 1
        try:
            if self.block:
                await asyncio.Event().wait()
            if self.fail:
                raise RuntimeError("sensitive exporter details")
            await super().emit(event)
        finally:
            self.active -= 1


def request(task_id: str = "task", user_id: str = "alice", text: str = "hello") -> AgentRequest:
    return AgentRequest(task_id, user_id, "conversation", text)


def final_response(text: str = "answer") -> LLMResponse:
    return LLMResponse(
        Message(MessageRole.ASSISTANT, text),
        FinishReason.STOP,
        usage=TokenUsage(10, 2, 12),
        request_id="gateway-request",
    )


def make_agent(
    *,
    llm: ControlledLLM | None = None,
    store: ControlledHistory | None = None,
    sink: FakeEventSink | None = None,
    config: AgentConfig | None = None,
) -> CoreAgent:
    return CoreAgent(
        config=config
        if config is not None
        else AgentConfig("model", instructions="App instructions"),
        llm_client=llm if llm is not None else ControlledLLM(),
        history_store=store if store is not None else ControlledHistory(),
        event_sink=sink,
    )


def error_code(result: AgentResult) -> str:
    assert result.status == AgentStatus.FAILED
    assert result.error is not None
    return result.error.code


@pytest.mark.asyncio
async def test_success_commits_only_new_messages_and_terminal_result() -> None:
    store = ControlledHistory()
    llm = ControlledLLM()
    sink = FakeEventSink()
    agent: Agent = make_agent(llm=llm, store=store, sink=sink)
    result = await agent.run(request())
    assert result == AgentResult("task", AgentStatus.COMPLETED, "answer")
    expected = (Message(MessageRole.USER, "hello"), Message(MessageRole.ASSISTANT, "answer"))
    assert store.commits["task"] == (request(), expected, result)
    assert store.loads == [("alice", "conversation")]
    assert len(llm.requests) == 1
    context, tools, model = llm.requests[0]
    assert context == (Message(MessageRole.SYSTEM, "App instructions"), expected[0])
    assert tools == ()
    assert model == "model"
    assert [event.kind for event in sink.events] == [
        EventKind.AGENT_STARTED,
        EventKind.LLM_REQUESTED,
        EventKind.LLM_COMPLETED,
        EventKind.AGENT_COMPLETED,
    ]
    assert sink.events[2].payload == {
        "request_id": "gateway-request",
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }
    assert all(event.task_id == "task" for event in sink.events)
    assert all(event.timestamp.utcoffset() is not None for event in sink.events)
    assert "App instructions" not in repr(sink.events)
    assert "hello" not in repr(sink.events)


@pytest.mark.asyncio
async def test_continuation_does_not_duplicate_history_or_persist_system_instructions() -> None:
    store = ControlledHistory()
    old = (Message(MessageRole.USER, "old question"), Message(MessageRole.ASSISTANT, "old answer"))
    store.histories[("alice", "conversation")] = old
    llm = ControlledLLM()
    await make_agent(store=store, llm=llm).run(request())
    assert llm.requests[0][0] == (
        Message(MessageRole.SYSTEM, "App instructions"),
        *old,
        Message(MessageRole.USER, "hello"),
    )
    assert await store.load_history("alice", "conversation") == (
        *old,
        Message(MessageRole.USER, "hello"),
        Message(MessageRole.ASSISTANT, "answer"),
    )
    assert len(store.commits["task"][1]) == 2


@pytest.mark.asyncio
async def test_empty_instructions_and_no_available_tools_even_with_configured_names() -> None:
    llm = ControlledLLM(final_response(""))
    result = await make_agent(
        llm=llm, config=AgentConfig("model", allowed_tool_names=("read",))
    ).run(request())
    assert result.text == ""
    assert llm.requests[0][0] == (Message(MessageRole.USER, "hello"),)
    assert llm.requests[0][1] == ()


@pytest.mark.asyncio
async def test_one_agent_can_run_parallel_requests_without_sharing_state() -> None:
    llm = ControlledLLM()
    llm.release = asyncio.Event()
    store = ControlledHistory()
    store.histories[("alice", "conversation")] = (Message(MessageRole.USER, "alice history"),)
    store.histories[("bob", "conversation")] = (Message(MessageRole.USER, "bob history"),)
    sink = FakeEventSink()
    agent = make_agent(llm=llm, store=store, sink=sink)
    first = asyncio.create_task(agent.run(request("alice-task", "alice", "alice request")))
    second = asyncio.create_task(agent.run(request("bob-task", "bob", "bob request")))
    try:
        await asyncio.wait_for(llm.both_started.wait(), 1)
        assert llm.active == 2
        llm.release.set()
        results = await asyncio.gather(first, second)
    finally:
        for task in (first, second):
            if not task.done():
                task.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
    assert {result.task_id for result in results} == {"alice-task", "bob-task"}
    for context, _, _ in llm.requests:
        assert len(context) == 3
        assert (context[1].content, context[2].content) in {
            ("alice history", "alice request"),
            ("bob history", "bob request"),
        }
    assert {message.content for message in store.commits["alice-task"][1]} == {
        "alice request",
        "answer",
    }
    assert {message.content for message in store.commits["bob-task"][1]} == {
        "bob request",
        "answer",
    }
    assert sum(event.kind == EventKind.AGENT_COMPLETED for event in sink.events) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("user_id", ""), ("text", " "), ("text", 123)])
async def test_invalid_runtime_request_is_rejected_before_io(field: str, value: object) -> None:
    req = request()
    object.__setattr__(req, field, value)  # Deliberately malformed external input.
    store, llm, sink = ControlledHistory(), ControlledLLM(), FakeEventSink()
    with pytest.raises(ValueError):
        await make_agent(store=store, llm=llm, sink=sink).run(req)
    assert store.loads == []
    assert store.attempts == []
    assert llm.requests == []
    assert sink.events == []


@pytest.mark.asyncio
async def test_oversized_input_is_rejected_before_io() -> None:
    store = ControlledHistory()
    with pytest.raises(ValueError, match="max_input_chars"):
        await make_agent(store=store, config=AgentConfig("model", max_input_chars=3)).run(request())
    assert store.loads == []
    assert store.attempts == []


@pytest.mark.asyncio
async def test_history_load_error_is_committed_with_empty_delta() -> None:
    store = ControlledHistory()
    store.load_error = HistoryStoreError(
        OperationError("history_unavailable", "History unavailable.")
    )
    llm = ControlledLLM()
    result = await make_agent(store=store, llm=llm).run(request())
    assert error_code(result) == "history_unavailable"
    assert store.commits["task"][1] == ()
    assert store.commits["task"][2] == result
    assert llm.requests == []


@pytest.mark.asyncio
async def test_llm_error_preserves_user_message_and_does_not_retry() -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    llm.error = LLMError(OperationError("rate_limit", "Gateway rate limit.", True))
    result = await make_agent(store=store, llm=llm).run(request())
    assert error_code(result) == "rate_limit"
    assert len(llm.requests) == 1
    assert store.commits["task"][1] == (Message(MessageRole.USER, "hello"),)


@pytest.mark.asyncio
async def test_unexpected_error_is_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    llm = ControlledLLM()
    llm.error = RuntimeError("sensitive provider details")
    sink = FakeEventSink()
    result = await make_agent(llm=llm, sink=sink).run(request())
    assert error_code(result) == "internal_error"
    assert "sensitive provider details" not in repr(result) + repr(sink.events) + caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,code",
    [
        (FinishReason.LENGTH, "output_limit"),
        (FinishReason.BLOCKED, "blocked"),
        (FinishReason.UNKNOWN, "llm_protocol_error"),
    ],
)
async def test_nonfinal_response_is_not_a_success(reason: FinishReason, code: str) -> None:
    llm = ControlledLLM(replace(final_response("partial"), finish_reason=reason))
    store = ControlledHistory()
    result = await make_agent(llm=llm, store=store).run(request())
    assert error_code(result) == code
    assert result.text is None
    assert store.commits["task"][1] == (Message(MessageRole.USER, "hello"),)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "wrong_type",
        "wrong_role",
        "wrong_content",
        "calls_without_reason",
        "reason_without_calls",
        "bad_usage",
        "bad_reason",
    ],
)
async def test_malformed_llm_response(case: str) -> None:
    response = final_response()
    if case == "wrong_type":
        response = cast("LLMResponse", object())
    elif case == "wrong_role":
        object.__setattr__(response.message, "role", MessageRole.USER)
    elif case == "wrong_content":
        object.__setattr__(response.message, "content", 123)
    elif case == "calls_without_reason":
        object.__setattr__(response.message, "tool_calls", (ToolCall("call", "read", "{}"),))
    elif case == "reason_without_calls":
        object.__setattr__(response, "finish_reason", FinishReason.TOOL_CALLS)
    elif case == "bad_usage":
        object.__setattr__(response, "usage", "invalid")
    else:
        object.__setattr__(response, "finish_reason", "invalid")
    store = ControlledHistory()
    result = await make_agent(llm=ControlledLLM(response), store=store).run(request())
    assert error_code(result) == "llm_protocol_error"
    assert store.commits["task"][1] == (Message(MessageRole.USER, "hello"),)


@pytest.mark.asyncio
async def test_last_iteration_does_not_persist_or_execute_an_unpaired_call() -> None:
    response = LLMResponse(
        Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("call", "read", "{}"),)),
        FinishReason.TOOL_CALLS,
    )
    store, llm = ControlledHistory(), ControlledLLM(response)
    result = await make_agent(
        store=store, llm=llm, config=AgentConfig("model", max_iterations=1)
    ).run(request())
    assert error_code(result) == "iteration_limit"
    assert store.commits["task"][1] == (Message(MessageRole.USER, "hello"),)
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_context_limit_includes_application_instructions() -> None:
    llm, store = ControlledLLM(), ControlledHistory()
    config = AgentConfig("model", instructions="x" * 500, max_context_chars=300)
    result = await make_agent(llm=llm, store=store, config=config).run(request())
    assert error_code(result) == "context_limit"
    assert llm.requests == []
    assert store.commits["task"][1] == (Message(MessageRole.USER, "hello"),)


@pytest.mark.asyncio
async def test_run_timeout_uses_separate_final_save_budget() -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    llm.release = asyncio.Event()
    config = AgentConfig("model", run_timeout_s=0.02, llm_timeout_s=1, final_save_timeout_s=0.5)
    result = await make_agent(store=store, llm=llm, config=config).run(request())
    assert error_code(result) == "run_timeout"
    assert store.commits["task"][2] == result
    assert llm.active == store.active_commits == 0


@pytest.mark.asyncio
async def test_llm_operation_timeout_is_distinct_from_run_timeout() -> None:
    llm = ControlledLLM()
    llm.release = asyncio.Event()
    config = AgentConfig("model", run_timeout_s=1, llm_timeout_s=0.01)
    result = await make_agent(llm=llm, config=config).run(request())
    assert error_code(result) == "llm_timeout"
    assert llm.active == 0


@pytest.mark.asyncio
async def test_history_operation_timeout_does_not_invent_history() -> None:
    store = ControlledHistory()
    store.load_release = asyncio.Event()
    result = await make_agent(store=store, config=AgentConfig("model", history_timeout_s=0.01)).run(
        request()
    )
    assert error_code(result) == "history_timeout"
    assert store.commits["task"][1] == ()


@pytest.mark.asyncio
async def test_external_cancellation_attempts_save_and_is_propagated() -> None:
    store, llm, sink = ControlledHistory(), ControlledLLM(), FakeEventSink()
    llm.release = asyncio.Event()
    task = asyncio.create_task(make_agent(store=store, llm=llm, sink=sink).run(request()))
    await asyncio.wait_for(llm.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _, delta, result = store.commits["task"]
    assert result.status == AgentStatus.CANCELLED
    assert delta == (Message(MessageRole.USER, "hello"),)
    assert sink.events[-1].kind == EventKind.AGENT_CANCELLED
    assert llm.active == store.active_commits == 0


@pytest.mark.asyncio
async def test_cancellation_during_load_saves_only_empty_delta() -> None:
    store = ControlledHistory()
    store.load_release = asyncio.Event()
    task = asyncio.create_task(make_agent(store=store).run(request()))
    await asyncio.wait_for(store.load_started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.commits["task"][1] == ()
    assert store.commits["task"][2].status == AgentStatus.CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True])
async def test_final_save_error_or_timeout_does_not_replace_cancellation(blocked: bool) -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    llm.release = asyncio.Event()
    if blocked:
        store.blocked_commits = {1}
    else:
        store.fail_commit = True
    config = AgentConfig("model", final_save_timeout_s=0.01)
    task = asyncio.create_task(make_agent(store=store, llm=llm, config=config).run(request()))
    await asyncio.wait_for(llm.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(store.attempts) == 1
    assert store.commits == {}
    assert store.active_commits == llm.active == 0


@pytest.mark.asyncio
async def test_commit_failure_is_not_returned_as_success() -> None:
    store, sink = ControlledHistory(), FakeEventSink()
    store.fail_commit = True
    with pytest.raises(HistoryStoreError):
        await make_agent(store=store, sink=sink).run(request())
    assert len(store.attempts) == 1
    assert sink.events[-1].kind == EventKind.AGENT_FAILED
    assert not any(event.kind == EventKind.AGENT_COMPLETED for event in sink.events)


@pytest.mark.asyncio
async def test_normal_commit_timeout_is_not_automatically_retried() -> None:
    store = ControlledHistory()
    store.blocked_commits = {1}
    with pytest.raises(HistoryStoreError) as error:
        await make_agent(store=store, config=AgentConfig("model", history_timeout_s=0.01)).run(
            request()
        )
    assert error.value.error.code == "history_timeout"
    assert len(store.attempts) == 1
    assert store.active_commits == 0


@pytest.mark.asyncio
async def test_deadline_during_commit_reuses_exact_snapshot_and_reports_uncertainty() -> None:
    store = ControlledHistory()
    store.blocked_commits = {1}
    config = AgentConfig("model", run_timeout_s=0.02, history_timeout_s=1)
    with pytest.raises(HistoryStoreError) as error:
        await make_agent(store=store, config=config).run(request())
    assert error.value.error.code == "history_timeout"
    assert len(store.attempts) == 2
    assert store.attempts[0] == store.attempts[1]
    assert store.active_commits == 0


@pytest.mark.asyncio
async def test_cancel_during_commit_preserves_snapshot_even_after_write_before_ack() -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    store.write_before_wait = True
    store.blocked_commits = {1}
    task = asyncio.create_task(make_agent(store=store, llm=llm).run(request()))
    await asyncio.wait_for(store.commit_started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(store.attempts) == 2
    assert store.attempts[0] == store.attempts[1]
    assert store.commits["task"][2].status == AgentStatus.COMPLETED
    assert len(await store.load_history("alice", "conversation")) == 2
    assert len(llm.requests) == 1
    assert store.active_commits == 0


@pytest.mark.asyncio
async def test_second_cancellation_interrupts_final_save_without_leaking_a_task() -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    store.blocked_commits = {1}
    llm.release = asyncio.Event()
    task = asyncio.create_task(make_agent(store=store, llm=llm).run(request()))
    await asyncio.wait_for(llm.started.wait(), 1)
    task.cancel()
    await asyncio.wait_for(store.commit_started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.active_commits == llm.active == 0
    assert len(store.attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("block,fail", [(False, True), (True, False)])
async def test_exporter_failure_does_not_consume_run_budget_or_expose_errors(
    block: bool,
    fail: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink = ControlledSink(block=block, fail=fail)
    config = AgentConfig("model", run_timeout_s=0.1, event_timeout_s=0.01)
    result = await make_agent(sink=sink, config=config).run(request())
    assert result.status == AgentStatus.COMPLETED
    assert sink.active == 0
    assert "sensitive exporter details" not in caplog.text


@pytest.mark.asyncio
async def test_invalid_request_type_does_not_access_dependencies() -> None:
    store = ControlledHistory()
    with pytest.raises(ValueError):
        await make_agent(store=store).run(cast("AgentRequest", object()))
    assert store.loads == []
    assert store.attempts == []


@pytest.mark.asyncio
async def test_corrupt_loaded_history_is_not_forwarded_to_llm_or_repaired_silently() -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    store.loaded_override = (
        Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("call", "read", "{}"),)),
    )
    result = await make_agent(store=store, llm=llm).run(request())
    assert error_code(result) == "invalid_history"
    assert store.commits["task"][1] == ()
    assert llm.requests == []


@pytest.mark.asyncio
async def test_deadline_final_save_timeout_surfaces_as_persistence_failure() -> None:
    store, llm = ControlledHistory(), ControlledLLM()
    llm.release = asyncio.Event()
    store.blocked_commits = {1}
    config = AgentConfig("model", run_timeout_s=0.01, final_save_timeout_s=0.01)
    with pytest.raises(HistoryStoreError) as error:
        await make_agent(store=store, llm=llm, config=config).run(request())
    assert error.value.error.code == "history_timeout"
    assert store.commits == {}
    assert len(store.attempts) == 1
    assert store.active_commits == llm.active == 0


@pytest.mark.asyncio
async def test_cancel_during_event_export_does_not_rewrite_committed_result() -> None:
    store = ControlledHistory()
    sink = ControlledSink(block=True)
    config = AgentConfig("model", event_timeout_s=0.01)
    task = asyncio.create_task(make_agent(store=store, sink=sink, config=config).run(request()))
    await asyncio.wait_for(sink.started.wait(), 1)
    assert store.commits["task"][2].status == AgentStatus.COMPLETED
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(store.attempts) == 1
    assert sink.active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("compacted", [False, True])
@pytest.mark.parametrize("failure", ["unexpected", "typed", "conflict"])
async def test_history_error_traceback_does_not_disclose_dependency_exception(
    compacted: bool,
    failure: str,
) -> None:
    import traceback

    from assistant.core import ContextConfig, ContextSummary, HistoryConflictError
    from assistant.core.state import RunState
    from tests.core.fakes import FakeCompactingHistoryStore

    marker = "HISTORY_DIAGNOSTIC_CONTROL_SECRET"

    class FailingStore(FakeCompactingHistoryStore):
        def fail(self) -> None:
            try:
                raise RuntimeError(marker)
            except RuntimeError as exc:
                if failure == "unexpected":
                    raise
                error_type = HistoryConflictError if failure == "conflict" else HistoryStoreError
                raise error_type(OperationError("history_conflict", "Safe storage error.")) from exc

        async def commit_run(
            self, request: AgentRequest, messages: Sequence[Message], result: AgentResult
        ) -> None:
            self.fail()

        async def commit_compacted_run(
            self,
            request: AgentRequest,
            messages: Sequence[Message],
            result: AgentResult,
            *,
            expected_revision: str,
            summary_update: ContextSummary | None,
        ) -> None:
            self.fail()

    from assistant.core import LLMClient
    from tests.core.test_context_management import BudgetLLM, text

    llm: LLMClient = BudgetLLM([text()]) if compacted else ControlledLLM()
    agent = CoreAgent(
        config=AgentConfig("model", context=ContextConfig(2000, 100) if compacted else None),
        llm_client=llm,
        history_store=FailingStore(),
    )
    state = RunState(request(), float("inf"))
    state.result = AgentResult("task", AgentStatus.COMPLETED, "done")
    state.history_revision = "0"
    with pytest.raises(HistoryStoreError) as caught:
        await agent._save(state, 1)
    assert marker not in str(caught.value)
    assert marker not in "".join(traceback.format_exception(caught.value))
    if failure == "conflict":
        assert isinstance(caught.value, HistoryConflictError)
    assert caught.value.error.code == (
        "history_unavailable" if failure == "unexpected" else "history_conflict"
    )
