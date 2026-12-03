"""HTTP adapter tests use MockTransport only; no external service is contacted."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import traceback
from collections.abc import AsyncIterator, Callable, Iterator
from typing import cast

import httpx
import pytest

from assistant.core import (
    AgentConfig,
    AgentRequest,
    AgentStatus,
    FinishReason,
    LLMClient,
    LLMError,
    Message,
    MessageRole,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from assistant.core.agent import CoreAgent
from assistant.core.llm import ChatCompletionsClient
from assistant.core.tools import ToolRegistry
from tests.core.fakes import FakeHistoryStore, FakeTool

_GATEWAY = "https://gateway.invalid/v1/chat/completions"
_MESSAGES = (Message(MessageRole.USER, "question"),)
_KEY = "test-secret-api-key"


@pytest.fixture(autouse=True)
def forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    attempts: list[str] = []

    def deny(*args: object, **kwargs: object) -> None:
        attempts.append("network")
        raise AssertionError("HTTP tests must only use MockTransport")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    yield
    assert attempts == []


def completion(
    *,
    content: object = "answer",
    reason: object = "stop",
    calls: object = None,
    usage: object = None,
) -> dict[str, object]:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    return {
        "id": "completion-id",
        "choices": [
            {"index": 0, "finish_reason": reason, "message": message},
        ],
        "usage": usage,
    }


def wire_call(id: str = "call", arguments: object = '{"text":"hello"}') -> dict[str, object]:
    return {"id": id, "type": "function", "function": {"name": "echo", "arguments": arguments}}


def mocked(
    data: object,
    *,
    status: int = 200,
    model: str | None = "gateway-model",
    api_key: str | None = _KEY,
    headers: dict[str, str] | None = None,
    max_response_bytes: int = 4 * 1024 * 1024,
) -> tuple[ChatCompletionsClient, list[httpx.Request], list[httpx.Response]]:
    requests: list[httpx.Request] = []
    responses: list[httpx.Response] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = httpx.Response(status, json=data, headers=headers)
        responses.append(response)
        return response

    return (
        ChatCompletionsClient(
            endpoint=_GATEWAY,
            model=model,
            api_key=api_key,
            transport=httpx.MockTransport(handle),
            max_response_bytes=max_response_bytes,
        ),
        requests,
        responses,
    )


@pytest.mark.asyncio
async def test_text_response_contract_usage_authentication_and_lifecycle() -> None:
    client, requests, responses = mocked(
        completion(
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
            }
        ),
        headers={"x-request-id": "gateway-request"},
    )
    async with client:
        llm: LLMClient = client
        result = await llm.complete(_MESSAGES, (), model="agent-model")
        assert not client.is_closed
    assert result.message == Message(MessageRole.ASSISTANT, "answer")
    assert result.finish_reason == FinishReason.STOP
    assert result.usage == TokenUsage(10, 3, 13)
    assert result.request_id == "gateway-request"
    assert client.is_closed and responses[0].is_closed
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST" and str(request.url) == _GATEWAY
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {
        "model": "agent-model",
        "messages": [{"role": "user", "content": "question"}],
        "stream": False,
        "n": 1,
    }
    await client.aclose()
    with pytest.raises(LLMError) as error:
        await client.complete(_MESSAGES, ())
    assert error.value.error.code == "llm_unavailable"
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_default_model_anonymous_gateway_and_missing_usage() -> None:
    client, requests, _ = mocked(completion(), api_key=None)
    async with client:
        result = await client.complete(_MESSAGES, ())
    assert result.usage is None and result.request_id == "completion-id"
    assert json.loads(requests[0].content)["model"] == "gateway-model"
    assert "authorization" not in requests[0].headers


@pytest.mark.asyncio
async def test_all_roles_tool_history_and_schema_are_serialized_without_changes() -> None:
    client, requests, _ = mocked(completion())
    raw_arguments = "{invalid JSON preserved for historical tool error}"
    messages = (
        Message(MessageRole.SYSTEM, "instructions"),
        Message(MessageRole.USER, "first"),
        Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("call", "echo", raw_arguments),)),
        Message(MessageRole.TOOL, '{"ok":false,"error":"invalid_arguments"}', tool_call_id="call"),
        Message(MessageRole.ASSISTANT, "previous answer"),
        Message(MessageRole.USER, "next"),
    )
    definition = ToolDefinition(
        "echo",
        "Description.",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "$defs": {"text": {"type": "string"}},
            "properties": {"text": {"$ref": "#/$defs/text"}},
        },
    )
    async with client:
        await client.complete(messages, (definition,))
    payload = json.loads(requests[0].content)
    assert [item["role"] for item in payload["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert payload["messages"][2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [wire_call(arguments=raw_arguments)],
    }
    assert payload["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call",
        "content": messages[3].content,
    }
    assert payload["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Description.",
                "parameters": definition.input_schema,
            },
        }
    ]
    assert definition.input_schema["properties"] == {"text": {"$ref": "#/$defs/text"}}


@pytest.mark.asyncio
async def test_native_calls_remain_structured_and_arguments_are_not_parsed() -> None:
    client, _, _ = mocked(
        completion(
            content=None,
            reason="tool_calls",
            calls=[
                wire_call("first", "{bad json"),
                wire_call("second", '{"text":"second"}'),
            ],
        )
    )
    async with client:
        result = await client.complete(_MESSAGES, ())
    assert result.finish_reason == FinishReason.TOOL_CALLS
    assert result.message.content is None
    assert result.message.tool_calls == (
        ToolCall("first", "echo", "{bad json"),
        ToolCall("second", "echo", '{"text":"second"}'),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,content,expected",
    [
        ("stop", "answer", FinishReason.STOP),
        ("length", None, FinishReason.LENGTH),
        ("content_filter", None, FinishReason.BLOCKED),
        ("blocked", "", FinishReason.BLOCKED),
        ("future-finish-reason", "text", FinishReason.UNKNOWN),
    ],
)
async def test_finish_reason_normalization(
    reason: str, content: str | None, expected: FinishReason
) -> None:
    client, _, _ = mocked(completion(content=content, reason=reason))
    async with client:
        result = await client.complete(_MESSAGES, ())
    assert result.finish_reason == expected
    assert result.message.content == (content if content is not None else "")


@pytest.mark.asyncio
async def test_refusal_is_explicitly_blocked_and_unknown_usage_is_not_invented() -> None:
    data = completion(content=None, usage={"prompt_tokens": 10})
    message = cast(
        "dict[str, object]",
        cast("dict[str, object]", cast("list[object]", data["choices"])[0])["message"],
    )
    message["refusal"] = "Cannot answer."
    client, _, _ = mocked(data)
    async with client:
        result = await client.complete(_MESSAGES, ())
    assert result.finish_reason == FinishReason.BLOCKED
    assert result.usage == TokenUsage(input_tokens=10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "not-object",
        "empty-choices",
        "multiple-choices",
        "choice-index",
        "missing-message",
        "role",
        "content-array",
        "null-text",
        "missing-finish",
        "finish-type",
        "legacy-function",
        "calls-type",
        "call-id",
        "call-type",
        "arguments-type",
        "duplicate-calls",
        "calls-without-reason",
        "reason-without-calls",
        "usage-type",
        "usage-bool",
        "usage-negative",
        "usage-float",
        "bad-id",
        "refusal-type",
    ],
)
async def test_malformed_completions_are_safe_protocol_errors(case: str) -> None:
    message: dict[str, object] = {"role": "assistant", "content": "answer"}
    choice: dict[str, object] = {"index": 0, "finish_reason": "stop", "message": message}
    data: dict[str, object] = {"choices": [choice], "id": "completion-id"}
    body: object = data
    if case == "not-object":
        body = []
    elif case == "empty-choices":
        data["choices"] = []
    elif case == "multiple-choices":
        data["choices"] = [choice, choice]
    elif case == "choice-index":
        choice["index"] = 1
    elif case == "missing-message":
        del choice["message"]
    elif case == "role":
        message["role"] = "user"
    elif case == "content-array":
        message["content"] = [{"type": "text", "text": "answer"}]
    elif case == "null-text":
        message["content"] = None
    elif case == "missing-finish":
        del choice["finish_reason"]
    elif case == "finish-type":
        choice["finish_reason"] = 123
    elif case == "legacy-function":
        message["function_call"] = {"name": "echo", "arguments": "{}"}
    elif case == "calls-type":
        message["tool_calls"] = {}
    elif case in (
        "call-id",
        "call-type",
        "arguments-type",
        "duplicate-calls",
        "calls-without-reason",
    ):
        item = wire_call()
        message["tool_calls"] = [item]
        choice["finish_reason"] = "tool_calls" if case != "calls-without-reason" else "stop"
        if case == "call-id":
            del item["id"]
        elif case == "call-type":
            item["type"] = "custom"
        elif case == "arguments-type":
            cast("dict[str, object]", item["function"])["arguments"] = {}
        elif case == "duplicate-calls":
            message["tool_calls"] = [item, item]
    elif case == "reason-without-calls":
        choice["finish_reason"] = "tool_calls"
    elif case == "usage-type":
        data["usage"] = "usage"
    elif case == "usage-bool":
        data["usage"] = {"prompt_tokens": True}
    elif case == "usage-negative":
        data["usage"] = {"completion_tokens": -1}
    elif case == "usage-float":
        data["usage"] = {"total_tokens": 1.5}
    elif case == "bad-id":
        data["id"] = 123
    elif case == "refusal-type":
        message["refusal"] = 123
    client, requests, responses = mocked(body)
    async with client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == "llm_protocol_error"
    assert error.value.__context__ is None
    assert len(requests) == 1 and responses[0].is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [b"not json", b"data: SSE\n\n", b'{"choices":[],"choices":[]}', b'{"x":NaN}']
)
async def test_non_json_and_ambiguous_json_are_rejected(body: bytes) -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async with ChatCompletionsClient(
        endpoint=_GATEWAY, model="model", transport=httpx.MockTransport(handle)
    ) as client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == "llm_protocol_error"
    assert error.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,code,retryable",
    [
        (400, "llm_request_rejected", False),
        (401, "authentication_error", False),
        (403, "authentication_error", False),
        (402, "budget_exceeded", False),
        (404, "llm_request_rejected", False),
        (422, "llm_request_rejected", False),
        (429, "rate_limit", True),
        (408, "llm_timeout", True),
        (504, "llm_timeout", True),
        (500, "llm_unavailable", True),
        (503, "llm_unavailable", True),
    ],
)
async def test_http_errors_do_not_leak_body_or_retry(
    status: int,
    code: str,
    retryable: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    client, requests, responses = mocked({"error": {"message": _KEY, "code": _KEY}}, status=status)
    async with client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == code and error.value.error.retryable is retryable
    assert _KEY not in repr(error.value) + caplog.text + "".join(
        traceback.format_exception(error.value)
    )
    assert len(requests) == 1 and responses[0].is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,identifier,code",
    [
        (400, "budget_exceeded", "budget_exceeded"),
        (429, "insufficient_quota", "budget_exceeded"),
        (400, "context_length_exceeded", "context_limit"),
    ],
)
async def test_known_machine_error_codes_are_normalized(
    status: int, identifier: str, code: str
) -> None:
    client, _, _ = mocked({"error": {"type": identifier, "message": "ignored"}}, status=status)
    async with client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == code


@pytest.mark.asyncio
async def test_redirect_is_not_followed_to_a_provider_or_another_host() -> None:
    client, requests, _ = mocked(
        {},
        status=307,
        headers={
            "location": "https://provider.invalid/chat/completions",
        },
    )
    async with client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == "llm_request_rejected"
    assert len(requests) == 1 and str(requests[0].url) == _GATEWAY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,code",
    [
        (httpx.ConnectError, "llm_unavailable"),
        (httpx.ReadError, "llm_unavailable"),
        (httpx.ReadTimeout, "llm_timeout"),
        (httpx.ConnectTimeout, "llm_timeout"),
        (httpx.WriteTimeout, "llm_timeout"),
        (httpx.PoolTimeout, "llm_timeout"),
        (httpx.DecodingError, "llm_protocol_error"),
    ],
)
async def test_transport_errors_are_sanitized_without_cause_or_retries(
    failure: type[httpx.RequestError],
    code: str,
) -> None:
    count = 0

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        raise failure(_KEY, request=request)

    async with ChatCompletionsClient(
        endpoint=_GATEWAY, model="model", transport=httpx.MockTransport(handle)
    ) as client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == code
    assert error.value.__context__ is None and count == 1
    assert _KEY not in "".join(traceback.format_exception(error.value))


@pytest.mark.asyncio
@pytest.mark.parametrize("suppress", [False, True])
async def test_total_request_timeout_is_enforced_even_if_transport_suppresses_cancel(
    suppress: bool,
) -> None:
    stopped = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if not suppress:
                raise
            return httpx.Response(200, json=completion())
        finally:
            stopped.set()
        raise AssertionError("unreachable")

    async with ChatCompletionsClient(
        endpoint=_GATEWAY, model="model", timeout_s=0.01, transport=httpx.MockTransport(handle)
    ) as client:
        with pytest.raises(LLMError) as error:
            await client.complete(_MESSAGES, ())
    assert error.value.error.code == "llm_timeout" and stopped.is_set()


@pytest.mark.asyncio
async def test_external_cancellation_is_propagated_without_retry() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        raise AssertionError("unreachable")

    async with ChatCompletionsClient(
        endpoint=_GATEWAY, model="model", transport=httpx.MockTransport(handle)
    ) as client:
        task = asyncio.create_task(client.complete(_MESSAGES, ()))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set() and not client.is_closed
    assert client.is_closed


class ControlledStream(httpx.AsyncByteStream):
    def __init__(self, *, block: bool) -> None:
        self.block = block
        self.started = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started.set()
        if self.block:
            await asyncio.Event().wait()
        yield b"x" * 100

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("block", [True, False])
async def test_response_body_is_closed_on_cancel_or_size_limit(block: bool) -> None:
    stream = ControlledStream(block=block)

    async def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    async with ChatCompletionsClient(
        endpoint=_GATEWAY,
        model="model",
        max_response_bytes=16,
        transport=httpx.MockTransport(handle),
    ) as client:
        task = asyncio.create_task(client.complete(_MESSAGES, ()))
        await asyncio.wait_for(stream.started.wait(), 1)
        if block:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(LLMError) as error:
                await task
            assert error.value.error.code == "llm_protocol_error"
        assert stream.closed


@pytest.mark.asyncio
async def test_native_round_with_real_adapter_and_mocked_http_preserves_history() -> None:
    requests: list[httpx.Request] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "agent-model"
        if len(requests) == 1:
            assert payload["tools"][0]["function"]["name"] == "echo"
            return httpx.Response(
                200, json=completion(content=None, reason="tool_calls", calls=[wire_call()])
            )
        assert payload["messages"][-1]["role"] == "tool"
        assert payload["messages"][-1]["tool_call_id"] == "call"
        assert json.loads(payload["messages"][-1]["content"])["content"] == "hello"
        return httpx.Response(200, json=completion(content="final answer"))

    registry, store = ToolRegistry(), FakeHistoryStore()
    registry.register(FakeTool())
    async with ChatCompletionsClient(
        endpoint=_GATEWAY, model="default", transport=httpx.MockTransport(handle)
    ) as client:
        agent = CoreAgent(
            config=AgentConfig("agent-model", allowed_tool_names=("echo",)),
            llm_client=client,
            history_store=store,
            tool_registry=registry,
        )
        result = await agent.run(AgentRequest("task", "alice", "c", "question"))
    assert result.status == AgentStatus.COMPLETED and result.text == "final answer"
    assert len(requests) == 2 and len(store.commits["task"][1]) == 4


@pytest.mark.parametrize(
    "options",
    [
        {"endpoint": "ftp://gateway.invalid/chat"},
        {"endpoint": "relative/chat/completions"},
        {"endpoint": "https://user:password@gateway.invalid/chat"},
        {"endpoint": f"{_GATEWAY}?key={_KEY}"},
        {"endpoint": f"{_GATEWAY}#fragment"},
        {"endpoint": f"{_GATEWAY}/{_KEY}", "api_key": _KEY},
        {"endpoint": _GATEWAY, "api_key": ""},
        {"endpoint": _GATEWAY, "api_key": "key\r\nInjected: value"},
        {"endpoint": _GATEWAY, "model": " "},
        {"endpoint": _GATEWAY, "timeout_s": 0},
        {"endpoint": _GATEWAY, "timeout_s": float("inf")},
        {"endpoint": _GATEWAY, "timeout_s": float("nan")},
        {"endpoint": _GATEWAY, "max_response_bytes": 0},
    ],
)
def test_invalid_configuration_is_rejected_without_exposing_credentials(
    options: dict[str, object],
) -> None:
    # Deliberately pass untyped external configuration through the runtime boundary.
    factory = cast("Callable[..., ChatCompletionsClient]", ChatCompletionsClient)
    with pytest.raises(ValueError) as error:
        factory(**options)
    assert _KEY not in str(error.value) and "password" not in str(error.value)
    assert error.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["model", "messages", "history", "schema"])
async def test_invalid_input_never_sends_http_request(case: str) -> None:
    client, requests, _ = mocked(completion(), model=None)
    messages: tuple[Message, ...] = _MESSAGES
    tools: tuple[ToolDefinition, ...] = ()
    model: str | None = "model"
    if case == "model":
        model = None
    elif case == "messages":
        messages = ()
    elif case == "history":
        messages = (Message(MessageRole.TOOL, "orphan", tool_call_id="call"),)
    else:
        tools = (ToolDefinition("echo", "desc", {"x": float("nan")}),)
    async with client:
        with pytest.raises(LLMError) as error:
            await client.complete(messages, tools, model=model)
    assert error.value.error.code == "llm_protocol_error"
    assert error.value.__context__ is None and requests == []


@pytest.mark.asyncio
async def test_owned_transport_closes_once_and_nested_context_does_not_close_outer_client() -> None:
    class TrackingTransport(httpx.MockTransport):
        closes = 0

        async def aclose(self) -> None:
            self.closes += 1
            await super().aclose()

    async def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion())

    transport = TrackingTransport(handle)
    client = ChatCompletionsClient(endpoint=_GATEWAY, model="model", transport=transport)
    async with client:
        with pytest.raises(RuntimeError):
            async with client:
                raise AssertionError("nested entry must be rejected")
        assert not client.is_closed
        await client.complete(_MESSAGES, ())
    assert client.is_closed and transport.closes == 1
    await client.aclose()
    assert transport.closes == 1


@pytest.mark.asyncio
async def test_single_http_pool_supports_parallel_requests_without_response_state_leak() -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = payload["messages"][0]["content"]
        await asyncio.sleep(0)
        return httpx.Response(200, json=completion(content=content))

    async with ChatCompletionsClient(
        endpoint=_GATEWAY, model="model", transport=httpx.MockTransport(handle)
    ) as client:
        first, second = await asyncio.gather(
            client.complete((Message(MessageRole.USER, "alice"),), ()),
            client.complete((Message(MessageRole.USER, "bob"),), ()),
        )
    assert first.message.content == "alice" and second.message.content == "bob"


@pytest.mark.asyncio
async def test_credential_echo_is_not_exported_as_request_id_and_empty_refusal_is_not_blocked() -> (
    None
):
    data = completion()
    choice = cast("dict[str, object]", cast("list[object]", data["choices"])[0])
    cast("dict[str, object]", choice["message"])["refusal"] = ""
    client, _, _ = mocked(data, headers={"x-request-id": _KEY})
    async with client:
        result = await client.complete(_MESSAGES, ())
    assert result.request_id is None and result.finish_reason == FinishReason.STOP


@pytest.mark.asyncio
async def test_default_transport_can_be_created_and_closed_without_network() -> None:
    async with ChatCompletionsClient(endpoint=_GATEWAY, model="model") as client:
        assert not client.is_closed
    assert client.is_closed
