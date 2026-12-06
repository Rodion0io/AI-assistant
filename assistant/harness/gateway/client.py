"""Composition adapter from Harness configuration to the approved Core client."""

from __future__ import annotations

from uuid import uuid4

import httpx
from opentelemetry.trace import get_current_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from assistant.core.llm import ChatCompletionsClient

from .config import GatewayConfig
from .metered import MeteredLLMClient, UsageLedger


class _TracingTransport(httpx.AsyncBaseTransport):
    """Propagate only trace context across the trusted HTTP boundary."""

    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        current = get_current_span()
        if current.is_recording():
            headers: dict[str, str] = {}
            TraceContextTextMapPropagator().inject(headers)
            call_id = str(uuid4())
            request.headers.update(headers)
            request.headers["x-litellm-call-id"] = call_id
            current.set_attribute("litellm.call_id", call_id)
        response = await self._transport.handle_async_request(request)
        current.set_attribute("http.response.status_code", response.status_code)
        return response

    async def aclose(self) -> None:
        await self._transport.aclose()


def create_llm_client(
    config: GatewayConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    required_first_tool: str | None = None,
) -> ChatCompletionsClient:
    """Create the Core LLMClient implementation pointed only at LiteLLM Proxy.

    ``transport`` exists for deterministic tests. Production assembly must omit it.
    The returned client owns its HTTP pool and must be closed after active runs.
    """

    return ChatCompletionsClient(
        endpoint=config.endpoint,
        api_key=config.api_key,
        model=config.model,
        timeout_s=config.timeout_s,
        max_response_bytes=config.max_response_bytes,
        output_limit_field=config.output_limit_field,
        transport=_TracingTransport(
            transport
            if transport is not None
            else httpx.AsyncHTTPTransport(retries=0, trust_env=False)
        ),
        required_first_tool=required_first_tool,
    )


def create_metered_llm_client(
    config: GatewayConfig,
    *,
    ledger: UsageLedger | None = None,
    labels: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    required_first_tool: str | None = None,
) -> MeteredLLMClient:
    """Gateway client with per-call JSON logging and token accounting."""

    return MeteredLLMClient(
        create_llm_client(config, transport=transport, required_first_tool=required_first_tool),
        ledger=ledger,
        labels=labels,
    )
