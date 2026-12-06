"""Client-side accounting and structured logging of every gateway call.

LiteLLM Proxy remains the authoritative source of spend and budgets (spend logs
in its database). This wrapper adds per-process token accounting and one JSON
log record per call, correlated by the gateway ``x-request-id``. Message
contents are never logged.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Self

from opentelemetry import trace

from assistant.core import (
    FinishReason,
    LLMError,
    LLMResponse,
    Message,
    TokenLimitedLLMClient,
    ToolDefinition,
)

from ..observability import mark_error, span

LOGGER_NAME = "assistant.gateway"
_RESERVED = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line; ``extra`` fields become top-level keys."""

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                data[key] = value
        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            data["trace_id"] = f"{context.trace_id:032x}"
            data["span_id"] = f"{context.span_id:016x}"
        if record.exc_info and record.exc_info[0] is not None:
            data["exc_type"] = record.exc_info[0].__name__
        return json.dumps(data, ensure_ascii=False, default=str)


def configure_json_logging(
    level: int = logging.INFO, *, logger_name: str = LOGGER_NAME
) -> logging.Handler:
    """Attach a JSON stderr handler to one application logger (idempotent)."""

    logger = logging.getLogger(logger_name)
    for handler in logger.handlers:
        if isinstance(handler.formatter, JsonLogFormatter):
            return handler
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return handler


@dataclass(slots=True)
class ModelUsage:
    calls: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    unknown_usage_calls: int = 0
    latency_ms: float = 0.0


@dataclass(slots=True)
class UsageLedger:
    """Token counters per model alias for one process / one assembly."""

    by_model: dict[str, ModelUsage] = field(default_factory=dict)

    def record(self, model: str, response: LLMResponse | None, latency_ms: float) -> None:
        entry = self.by_model.setdefault(model, ModelUsage())
        entry.calls += 1
        entry.latency_ms += latency_ms
        if response is None:
            entry.failures += 1
            return
        usage = response.usage
        if usage is None or usage.total_tokens is None:
            entry.unknown_usage_calls += 1
        if usage is not None:
            entry.input_tokens += usage.input_tokens or 0
            entry.output_tokens += usage.output_tokens or 0
            entry.total_tokens += usage.total_tokens or (
                (usage.input_tokens or 0) + (usage.output_tokens or 0)
            )

    @property
    def total_tokens(self) -> int:
        return sum(entry.total_tokens for entry in self.by_model.values())

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        return {
            model: {
                "calls": entry.calls,
                "failures": entry.failures,
                "input_tokens": entry.input_tokens,
                "output_tokens": entry.output_tokens,
                "total_tokens": entry.total_tokens,
                "unknown_usage_calls": entry.unknown_usage_calls,
                "avg_latency_ms": round(entry.latency_ms / entry.calls, 1) if entry.calls else 0,
            }
            for model, entry in self.by_model.items()
        }


class MeteredLLMClient:
    """Wraps the Core gateway client; implements the same LLM protocols.

    ``purpose`` and ``task_id`` labels are supplied by the trusted assembly
    (for example ``response`` / ``compaction``) and only go to logs.
    """

    def __init__(
        self,
        inner: TokenLimitedLLMClient,
        *,
        ledger: UsageLedger | None = None,
        logger: logging.Logger | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        self._inner = inner
        self.ledger = ledger if ledger is not None else UsageLedger()
        self._logger = logger if logger is not None else logging.getLogger(LOGGER_NAME)
        self._labels = dict(labels or {})

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
    ) -> LLMResponse:
        return await self._metered(messages, tools, model=model, max_output_tokens=None)

    async def complete_with_budget(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int,
    ) -> LLMResponse:
        return await self._metered(
            messages, tools, model=model, max_output_tokens=max_output_tokens
        )

    async def _metered(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int | None,
    ) -> LLMResponse:
        with span("llm.call", {"gen_ai.request.model": model, "openinference.span.kind": "LLM"}):
            return await self._complete(
                messages, tools, model=model, max_output_tokens=max_output_tokens
            )

    async def _complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int | None,
    ) -> LLMResponse:
        started = time.perf_counter()
        response: LLMResponse | None = None
        error_code: str | None = None
        status = "ok"
        try:
            if max_output_tokens is None:
                response = await self._inner.complete(messages, tools, model=model)
            else:
                response = await self._inner.complete_with_budget(
                    messages, tools, model=model, max_output_tokens=max_output_tokens
                )
            return response
        except LLMError as exc:
            status, error_code = "error", exc.error.code
            raise
        except BaseException:
            status, error_code = "aborted", "cancelled_or_unexpected"
            raise
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            self.ledger.record(model, response, latency_ms)
            self._log(
                model=model,
                status=status,
                error_code=error_code,
                response=response,
                latency_ms=latency_ms,
                messages=len(messages),
                tools=len(tools),
                max_output_tokens=max_output_tokens,
            )

    def _log(
        self,
        *,
        model: str,
        status: str,
        error_code: str | None,
        response: LLMResponse | None,
        latency_ms: float,
        messages: int,
        tools: int,
        max_output_tokens: int | None,
    ) -> None:
        usage = response.usage if response is not None else None
        current = trace.get_current_span()
        if response is not None:
            current.set_attribute("gen_ai.response.finish_reasons", [str(response.finish_reason)])
            if response.request_id is not None:
                current.set_attribute("litellm.request_id", response.request_id)
            if response.finish_reason == FinishReason.LENGTH:
                mark_error(current, "output_limit")
        if usage is not None:
            for key, value in (
                ("gen_ai.usage.input_tokens", usage.input_tokens),
                ("gen_ai.usage.output_tokens", usage.output_tokens),
                ("llm.token_count.total", usage.total_tokens),
            ):
                if value is not None:
                    current.set_attribute(key, value)
        if error_code is not None:
            mark_error(current, error_code)
        extra: dict[str, object] = {
            "event": "llm.call",
            "model": model,
            "status": status,
            "latency_ms": round(latency_ms, 1),
            "messages": messages,
            "tools": tools,
            "max_output_tokens": max_output_tokens,
            "request_id": response.request_id if response is not None else None,
            "finish_reason": str(response.finish_reason) if response is not None else None,
            "tool_calls": len(response.message.tool_calls) if response is not None else 0,
            "input_tokens": usage.input_tokens if usage is not None else None,
            "output_tokens": usage.output_tokens if usage is not None else None,
            "total_tokens": usage.total_tokens if usage is not None else None,
            "error_code": error_code,
            **self._labels,
        }
        level = logging.INFO if status == "ok" else logging.WARNING
        self._logger.log(level, "llm.call", extra=extra)
