"""Basic text-only Agent Loop; no tool execution or infrastructure implementations."""

import asyncio
import logging
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime

from .context import (
    ContextError,
    build_context,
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
)
from .state import RunState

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
    ) -> None:
        self._config = replace(config)
        self._llm = llm_client
        self._history = history_store
        self._events = event_sink

    async def run(self, request: AgentRequest) -> AgentResult:
        validate_request(request, self._config.max_input_chars)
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
                self._check_deadline(state)
                await self._save(state, self._config.history_timeout_s)
        except TimeoutError:
            if state.commit_result is not None:
                # Commit might already have succeeded. Never change its payload.
                await self._save(state, self._config.final_save_timeout_s)
                raise HistoryStoreError(
                    OperationError("history_timeout", "Run deadline expired during history commit.")
                ) from None
            state.result = self._failed(state, "run_timeout", "Run deadline was reached.")
            await self._save(state, self._config.final_save_timeout_s)

    async def _execute(self, state: RunState) -> AgentResult:
        try:
            try:
                async with asyncio.timeout(self._config.history_timeout_s):
                    history = await self._history.load_history(
                        state.request.user_id, state.request.conversation_id
                    )
            except TimeoutError:
                return self._failed(state, "history_timeout", "History load timed out.")
            validate_history(history)
            state.history = deepcopy(tuple(history))
            state.messages.append(Message(MessageRole.USER, state.request.text))
            context = build_context(
                self._config.instructions,
                state.history,
                state.messages,
                self._config.max_context_chars,
            )
            self._check_deadline(state)
            if state.iterations >= self._config.max_iterations:
                return self._failed(state, "iteration_limit", "LLM iteration limit was reached.")
            state.iterations += 1
            self._record(state, EventKind.LLM_REQUESTED)
            try:
                async with asyncio.timeout(self._config.llm_timeout_s):
                    response = await self._llm.complete(context, (), model=self._config.model)
            except TimeoutError:
                return self._failed(state, "llm_timeout", "LLM request timed out.")
            self._check_deadline(state)
            self._validate_response(response)
            response = deepcopy(response)
            state.usage = response.usage
            self._record_response(state, response)
            if response.message.tool_calls:
                return self._failed(
                    state,
                    "tool_calls_not_supported",
                    "Tool execution is not implemented at this stage.",
                )
            if response.finish_reason != FinishReason.STOP:
                codes = {
                    FinishReason.LENGTH: ("output_limit", "LLM output limit was reached."),
                    FinishReason.BLOCKED: ("blocked", "LLM response was blocked."),
                    FinishReason.UNKNOWN: ("llm_protocol_error", "LLM finish reason is unknown."),
                }
                code, message = codes[response.finish_reason]
                return self._failed(state, code, message)
            state.messages.append(response.message)
            return AgentResult(
                state.request.task_id, AgentStatus.COMPLETED, response.message.content
            )
        except HistoryStoreError as exc:
            return AgentResult(state.request.task_id, AgentStatus.FAILED, error=exc.error)
        except LLMError as exc:
            return AgentResult(state.request.task_id, AgentStatus.FAILED, error=exc.error)
        except ContextError as exc:
            return self._failed(state, exc.code, str(exc))
        except TimeoutError:
            # Raised explicitly at a checkpoint; operation timeouts are handled above.
            raise
        except Exception as exc:
            logger.error("Agent dependency/internal failure: %s", type(exc).__name__)
            return self._failed(state, "internal_error", "Agent could not complete the run.")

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
        if asyncio.get_running_loop().time() >= state.deadline:
            raise TimeoutError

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
