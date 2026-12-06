"""Composition adapter from Harness configuration to the approved Core client."""

from __future__ import annotations

import httpx

from assistant.core.llm import ChatCompletionsClient

from .config import GatewayConfig
from .metered import MeteredLLMClient, UsageLedger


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
        transport=transport,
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
