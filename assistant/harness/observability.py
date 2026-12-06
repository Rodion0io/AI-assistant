"""Metadata-only application tracing for the local Phoenix collector."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.util.types import Attributes

from assistant.core import AgentEvent, EventKind

LOGGER_NAME = "assistant.observability"
logger = logging.getLogger(LOGGER_NAME)
_tracer: ContextVar[trace.Tracer | None] = ContextVar("assistant_tracer", default=None)
_noop_tracer = trace.NoOpTracer()
_EVENT_FIELDS = ("error_code", "purpose", "model", "ok")


class TracingConfigError(ValueError):
    """Invalid destination for the local trace exporter."""


@contextmanager
def use_tracer(tracer: trace.Tracer) -> Iterator[None]:
    token = _tracer.set(tracer)
    try:
        yield
    finally:
        _tracer.reset(token)


@contextmanager
def export_to_phoenix(endpoint: str) -> Iterator[None]:
    if not endpoint:
        yield
        return
    try:
        url = urlsplit(endpoint)
        valid = (
            url.scheme == "http"
            and url.netloc in {f"{host}:{url.port}" for host in ("127.0.0.1", "localhost")}
            and url.port is not None
            and url.path == "/v1/traces"
            and "?" not in endpoint
            and "#" not in endpoint
            and not any(char.isspace() for char in endpoint)
        )
    except ValueError:
        valid = False
    if not valid:
        raise TracingConfigError("ASSISTANT_OTLP_ENDPOINT must be a local HTTP /v1/traces URL.")
    provider = TracerProvider(
        resource=Resource(
            {"service.name": "personal-assistant", "openinference.project.name": "default"}
        ),
        shutdown_on_exit=False,
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=2)))
    try:
        with use_tracer(provider.get_tracer(__name__)):
            yield
    finally:
        provider.shutdown()


@contextmanager
def span(name: str, attributes: Attributes = None) -> Iterator[trace.Span]:
    with (_tracer.get() or _noop_tracer).start_as_current_span(
        name, attributes=attributes, record_exception=False, set_status_on_exception=False
    ) as current:
        try:
            yield current
        except BaseException:
            current.set_status(trace.StatusCode.ERROR)
            raise


def mark_error(current: trace.Span, code: str) -> None:
    current.set_attribute("error.type", code)
    current.set_status(trace.StatusCode.ERROR)


class TraceEventSink:
    """Keep the original event times and export only selected Core metadata."""

    def __init__(self, parent: trace.Span) -> None:
        self._parent = parent

    async def emit(self, event: AgentEvent) -> None:
        attrs: dict[str, str | bool] = {}
        for field in _EVENT_FIELDS:
            value = event.payload.get(field)
            if isinstance(value, (str, bool)):
                attrs[field] = value
        name = str(event.kind)
        self._parent.add_event(name, attrs, timestamp=int(event.timestamp.timestamp() * 1e9))
        level = (
            logging.WARNING
            if event.kind in (EventKind.AGENT_FAILED, EventKind.AGENT_CANCELLED)
            else logging.INFO
        )
        logger.log(
            level,
            name,
            extra={
                "event": name,
                "task_id": event.task_id,
                "event_at": event.timestamp.isoformat(),
                **attrs,
            },
        )
