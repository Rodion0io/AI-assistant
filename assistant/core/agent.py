"""Native tool-calling Agent Loop with injected infrastructure and tool implementations."""

import asyncio
import logging
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime

from .context import (
    ContextError,
    build_context,
    tool_result_message,
    validate_history,
    validate_message,
    validate_request,
)
from .contracts import (
    AgentConfig,
    AgentEvent,
    AgentRequest,
    AgentResult,
    AgentStatus,
    EventKind,
    EventSink,
    FinishReason,
    HistoryStore,
    HistoryStoreError,
    JsonValue,
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    TokenUsage,
    ToolResult,
    WorkspaceAccessError,
)
from .state import RunState
from .tools import ToolDispatcher, ToolRegistry
from .tools.dispatcher import check_active, failure

logger = logging.getLogger(__name__)


class CoreAgent:
    """Implements Agent via injected dependencies; all mutable run data is local.

    Malformed requests raise ValueError before I/O. Valid runs return AgentResult
    after commit; save failures raise HistoryStoreError. External cancellation
    always propagates, following one bounded best-effort save attempt.
    """

    def __init__(
        self,
        *,
        config: AgentConfig,
        llm_client: LLMClient,
        history_store: HistoryStore,
        event_sink: EventSink | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self._config = replace(config)
        self._llm = llm_client
        self._history = history_store
        self._events = event_sink
        self._registry = tool_registry if tool_registry is not None else ToolRegistry()
        self._dispatcher = ToolDispatcher(self._registry, self._config)

    async def run(self, request: AgentRequest) -> AgentResult:
        validate_request(request, self._config.max_input_chars)
        self._registry.freeze()
        state = RunState(
            replace(request), asyncio.get_running_loop().time() + self._config.run_timeout_s
        )
        self._record(state, EventKind.AGENT_STARTED)
        try:
            try:
                await self._run_and_save(state)
            except HistoryStoreError as exc:
                self._record(state, EventKind.AGENT_FAILED, {"error_code": exc.error.code})
                await self._emit_events(state)
                raise
            assert state.result is not None
            kind = (
                EventKind.AGENT_COMPLETED
                if state.result.status == AgentStatus.COMPLETED
                else EventKind.AGENT_FAILED
            )
            payload: dict[str, JsonValue] = {}
            if state.result.error is not None:
                payload["error_code"] = state.result.error.code
            self._record(state, kind, payload)
            await self._emit_events(state)
            return state.result
        except asyncio.CancelledError:
            if state.commit_result is None:
                self._close_pending(state)
                state.result = self._failed(
                    state, "cancelled", "Run was cancelled.", cancelled=True
                )
            if not state.committed:
                try:
                    await self._save(state, self._config.final_save_timeout_s)
                except Exception:
                    # No exporter/save error may replace external cancellation.
                    logger.warning("Final history save failed during cancellation")
            self._record(state, EventKind.AGENT_CANCELLED)
            await self._emit_events(state)
            raise

    async def _run_and_save(self, state: RunState) -> None:
        try:
            async with asyncio.timeout_at(state.deadline):
                state.result = await self._execute(state)
                self._close_pending(state)
                self._check_deadline(state)
                await self._save(state, self._config.history_timeout_s)
        except TimeoutError:
            if state.commit_result is not None:
                # Commit might already have succeeded. Never change its payload.
                await self._save(state, self._config.final_save_timeout_s)
                raise HistoryStoreError(
                    OperationError("history_timeout", "Run deadline expired during history commit.")
                ) from None
            self._close_pending(state)
            state.result = self._failed(state, "run_timeout", "Run deadline was reached.")
            await self._save(state, self._config.final_save_timeout_s)

    async def _execute(self, state: RunState) -> AgentResult:
        try:
            self._registry.validate_scope(state.request)
            try:
                async with asyncio.timeout(self._config.history_timeout_s):
                    history = await self._history.load_history(
                        state.request.user_id, state.request.conversation_id
                    )
            except TimeoutError:
                return self._failed(state, "history_timeout", "History load timed out.")
            validate_history(history)
            state.history = deepcopy(tuple(history))
            state.seen_tool_call_ids.update(
                call.id for message in state.history for call in message.tool_calls
            )
            state.messages.append(Message(MessageRole.USER, state.request.text))
            while state.iterations < self._config.max_iterations:
                self._check_deadline(state)
                definitions = self._registry.definitions(self._config.allowed_tool_names)
                context = build_context(
                    self._config.instructions,
                    state.history,
                    state.messages,
                    self._config.max_context_chars,
                    definitions,
                )
                self._check_deadline(state)
                state.iterations += 1
                self._record(state, EventKind.LLM_REQUESTED)
                try:
                    async with asyncio.timeout(self._config.llm_timeout_s):
                        response = await self._llm.complete(
                            context, definitions, model=self._config.model
                        )
                except TimeoutError:
                    return self._failed(state, "llm_timeout", "LLM request timed out.")
                self._check_deadline(state)
                self._validate_response(response)
                response = deepcopy(response)
                self._accumulate_usage(state, response.usage)
                self._record_response(state, response)
                calls = response.message.tool_calls
                if calls:
                    if len(calls) > self._config.max_tool_calls_per_response:
                        return self._failed(state, "llm_protocol_error", "Too many tool calls.")
                    if any(call.id in state.seen_tool_call_ids for call in calls):
                        return self._failed(state, "llm_protocol_error", "Tool call ID was reused.")
                    if state.iterations == self._config.max_iterations:
                        return self._failed(
                            state, "iteration_limit", "LLM iteration limit was reached."
                        )
                    state.messages.append(response.message)
                    state.pending_calls.extend(calls)
                    state.seen_tool_call_ids.update(call.id for call in calls)
                    await self._execute_tools(state)
                    continue
                if response.finish_reason != FinishReason.STOP:
                    codes = {
                        FinishReason.LENGTH: ("output_limit", "LLM output limit was reached."),
                        FinishReason.BLOCKED: ("blocked", "LLM response was blocked."),
                        FinishReason.UNKNOWN: (
                            "llm_protocol_error",
                            "LLM finish reason is unknown.",
                        ),
                    }
                    code, message = codes[response.finish_reason]
                    return self._failed(state, code, message)
                state.messages.append(response.message)
                return AgentResult(
                    state.request.task_id, AgentStatus.COMPLETED, response.message.content
                )
            return self._failed(state, "iteration_limit", "LLM iteration limit was reached.")
        except (HistoryStoreError, LLMError, WorkspaceAccessError) as exc:
            return AgentResult(state.request.task_id, AgentStatus.FAILED, error=exc.error)
        except ContextError as exc:
            return self._failed(state, exc.code, str(exc))
        except TimeoutError:
            raise
        except Exception as exc:
            logger.error("Agent dependency/internal failure: %s", type(exc).__name__)
            return self._failed(state, "internal_error", "Agent could not complete the run.")

    async def _execute_tools(self, state: RunState) -> None:
        while state.pending_calls:
            self._check_deadline(state)
            # Yield even if previous tools completed synchronously, so queued
            # cancellation/deadline callbacks run before another tool can start.
            await asyncio.sleep(0)
            self._check_deadline(state)
            call = state.pending_calls[0]
            state.active_tool_call_id = call.id
            self._record(state, EventKind.TOOL_STARTED, {"tool_call_id": call.id})
            try:
                result = await self._dispatcher.dispatch(
                    call, state.request, deadline=state.deadline
                )
            except WorkspaceAccessError as exc:
                self._append_tool_result(state, ToolResult(call.id, False, error=exc.error))
                raise
            self._append_tool_result(state, result)

    def _append_tool_result(self, state: RunState, result: ToolResult) -> None:
        state.messages.append(tool_result_message(result))
        state.pending_calls.pop(0)
        state.active_tool_call_id = None
        payload: dict[str, JsonValue] = {"tool_call_id": result.tool_call_id, "ok": result.ok}
        if result.error is not None:
            payload["error_code"] = result.error.code
        self._record(state, EventKind.TOOL_COMPLETED, payload)

    def _close_pending(self, state: RunState) -> None:
        active = state.active_tool_call_id
        while state.pending_calls:
            call = state.pending_calls[0]
            was_active = call.id == active
            result = failure(
                call.id,
                "outcome_unknown" if was_active else "not_executed",
                "Tool was interrupted; its outcome is unknown."
                if was_active
                else "Tool was not executed because the run stopped.",
            )
            if was_active:
                self._append_tool_result(state, result)
            else:
                state.messages.append(tool_result_message(result))
                state.pending_calls.pop(0)
        state.active_tool_call_id = None

    @staticmethod
    def _accumulate_usage(state: RunState, usage: TokenUsage | None) -> None:
        if state.iterations == 1:
            state.usage = usage
        elif state.usage is None or usage is None:
            state.usage = None
        else:
            previous = state.usage

            def total(left: int | None, right: int | None) -> int | None:
                return left + right if left is not None and right is not None else None

            state.usage = TokenUsage(
                total(previous.input_tokens, usage.input_tokens),
                total(previous.output_tokens, usage.output_tokens),
                total(previous.total_tokens, usage.total_tokens),
            )

    @staticmethod
    def _validate_response(response: LLMResponse) -> None:
        try:
            if not isinstance(response, LLMResponse):
                raise ValueError("invalid response type")
            validate_message(response.message)
            if response.message.role != MessageRole.ASSISTANT:
                raise ValueError("response must be from assistant")
            if not isinstance(response.finish_reason, FinishReason):
                raise ValueError("invalid finish reason")
            has_calls = bool(response.message.tool_calls)
            if (response.finish_reason == FinishReason.TOOL_CALLS) != has_calls:
                raise ValueError("finish reason and tool calls disagree")
            if response.request_id is not None and not isinstance(response.request_id, str):
                raise ValueError("invalid request ID")
            if response.usage is not None:
                if not isinstance(response.usage, TokenUsage):
                    raise ValueError("invalid usage")
                replace(response.usage)
        except (ValueError, TypeError, AttributeError) as exc:
            raise LLMError(
                OperationError("llm_protocol_error", "LLM returned an invalid response.")
            ) from exc

    async def _save(self, state: RunState, timeout_s: float) -> None:
        if state.commit_result is None:
            assert state.result is not None
            state.commit_messages = tuple(state.messages)
            state.commit_result = state.result
        assert state.commit_messages is not None
        try:
            async with asyncio.timeout(timeout_s):
                await self._history.commit_run(
                    state.request, state.commit_messages, state.commit_result
                )
            state.committed = True
        except HistoryStoreError:
            raise
        except Exception as exc:
            raise HistoryStoreError(
                OperationError(
                    "history_timeout" if isinstance(exc, TimeoutError) else "history_unavailable",
                    "History commit could not be confirmed.",
                )
            ) from exc

    def _record(
        self,
        state: RunState,
        kind: EventKind,
        payload: dict[str, JsonValue] | None = None,
    ) -> None:
        if self._events is not None:
            state.events.append(
                AgentEvent(state.request.task_id, kind, datetime.now(UTC), payload or {})
            )

    def _record_response(self, state: RunState, response: LLMResponse) -> None:
        payload: dict[str, JsonValue] = {}
        if response.request_id is not None:
            payload["request_id"] = response.request_id
        if response.usage is not None:
            payload["usage"] = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        self._record(state, EventKind.LLM_COMPLETED, payload)

    async def _emit_events(self, state: RunState) -> None:
        # Export outside the work deadline: telemetry cannot consume the LLM/save budget.
        if self._events is None:
            return
        while state.events:
            event = state.events.pop(0)
            try:
                async with asyncio.timeout(self._config.event_timeout_s):
                    await self._events.emit(event)
            except Exception:
                logger.warning("Agent event could not be exported")

    @staticmethod
    def _check_deadline(state: RunState) -> None:
        check_active(state.deadline)

    @staticmethod
    def _failed(
        state: RunState,
        code: str,
        message: str,
        *,
        cancelled: bool = False,
    ) -> AgentResult:
        return AgentResult(
            state.request.task_id,
            AgentStatus.CANCELLED if cancelled else AgentStatus.FAILED,
            error=OperationError(code, message),
        )
