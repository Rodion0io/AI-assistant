from __future__ import annotations

import io
import json
import logging
from datetime import UTC, datetime, timedelta
from functools import partial

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from assistant.core import AgentRequest, AgentStatus
from assistant.harness import agent
from assistant.harness.gateway import GatewayConfig, SpendLogsConfig, create_metered_llm_client
from assistant.harness.gateway.metered import LOGGER_NAME, JsonLogFormatter
from assistant.harness.gateway.usage import SpendLogQuery, SpendLogsClient
from assistant.harness.observability import span, use_tracer
from tests.core.fakes import FakeHistoryStore


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_trace_and_logs_correlate_gateway_call_without_content(
    monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    headers: dict[str, str] = {}
    prompt = "private-prompt-sentinel"
    answer = "private-answer-sentinel"
    key = "test-key-not-for-telemetry"

    def respond(request: httpx.Request) -> httpx.Response:
        for field in ("traceparent", "x-litellm-call-id"):
            headers[field] = request.headers[field]
        assert "baggage" not in request.headers
        if fail:
            return httpx.Response(503, json={"error": {"message": answer}})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-demo",
                "choices": [
                    {"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            },
        )

    monkeypatch.setattr(
        agent,
        "create_metered_llm_client",
        partial(create_metered_llm_client, transport=httpx.MockTransport(respond)),
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    logger = logging.getLogger(LOGGER_NAME)
    monkeypatch.setattr(logger, "level", logging.INFO)
    logger.addHandler(handler)
    try:
        with use_tracer(provider.get_tracer(__name__)), span("telegram.message"):
            result = await agent.run_agent(
                AgentRequest("task", "private-user", "private-conversation", prompt),
                FakeHistoryStore(),
                gateway_config=GatewayConfig("http://gateway/v1/chat/completions", "model", key),
            )
        spans = {item.name: item for item in exporter.get_finished_spans()}
    finally:
        logger.removeHandler(handler)
        provider.shutdown()

    call = spans["llm.call"]
    run = spans["agent.run"]
    assert call.context is not None and run.context is not None
    assert call.parent == run.context
    assert run.parent == spans["telegram.message"].context
    log = json.loads(stream.getvalue())
    assert log["trace_id"] == f"{call.context.trace_id:032x}"
    assert headers["traceparent"] == (
        f"00-{log['trace_id']}-{call.context.span_id:016x}-{call.context.trace_flags:02x}"
    )
    assert call.attributes and call.attributes["litellm.call_id"] == headers["x-litellm-call-id"]
    assert result.status == (AgentStatus.FAILED if fail else AgentStatus.COMPLETED)
    if fail:
        assert call.status.status_code == run.status.status_code == StatusCode.ERROR
        assert log["error_code"] == "llm_unavailable"
    else:
        assert call.attributes["litellm.request_id"] == log["request_id"] == "chatcmpl-demo"
        assert call.attributes["gen_ai.usage.input_tokens"] == 2
        assert call.attributes["gen_ai.usage.output_tokens"] == 3
    assert any(event.name == "agent.started" for event in run.events)
    captured = stream.getvalue() + "".join(item.to_json() for item in spans.values())
    for private in (prompt, answer, key, "private-user", "private-conversation"):
        assert private not in captured


@pytest.mark.asyncio
async def test_spend_row_lookup_sends_id_to_gateway() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/spend/logs/v2"
        assert request.url.params["search"] == "call-abc"
        return httpx.Response(200, json={"data": [{"request_id": "chatcmpl-demo", "spend": 0.01}]})

    config = SpendLogsConfig("http://gateway", "test-admin-key")
    now = datetime.now(UTC)
    async with SpendLogsClient(config, transport=httpx.MockTransport(respond)) as client:
        page = await client.list_logs(
            SpendLogQuery(now - timedelta(days=1), now, request_id="call-abc")
        )
    assert page.records[0].request_id == "chatcmpl-demo"
    assert page.records[0].spend_usd == 0.01
