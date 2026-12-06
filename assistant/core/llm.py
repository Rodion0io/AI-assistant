"""Own non-streaming Chat Completions adapter for one configured LLM gateway."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from math import isfinite
from types import TracebackType
from typing import Self, cast

import httpx

from .context import validate_history
from .contracts import (
    FinishReason,
    JsonValue,
    LLMError,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


def _error(code: str, message: str, *, retryable: bool = False) -> LLMError:
    return LLMError(OperationError(code, message, retryable))


def _object(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return cast("dict[str, object]", value)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _json(data: bytes) -> object:
    return cast(
        "object",
        json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant),
    )


def _cancel_checkpoint() -> None:
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


class ChatCompletionsClient:
    """LLMClient implementation, owning its HTTP pool and optional test transport.

    endpoint is the complete gateway URL supplied by trusted application assembly,
    never by a user/model. No provider defaults, redirects, environment proxies,
    SDKs, streaming completions or retries. Use async with or await aclose().
    """

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
        max_response_bytes: int = 4 * 1024 * 1024,
        transport: httpx.AsyncBaseTransport | None = None,
        output_limit_field: str = "max_completion_tokens",
        required_first_tool: str | None = None,
    ) -> None:
        try:
            if output_limit_field not in ("max_completion_tokens", "max_tokens"):
                raise ValueError
            url = httpx.URL(endpoint)
            if (
                url.scheme not in ("http", "https")
                or not url.host
                or url.userinfo
                or url.query
                or url.fragment
                or any(ord(char) < 32 for char in endpoint)
            ):
                raise ValueError
            if api_key is not None and (not api_key or not all(32 < ord(c) < 127 for c in api_key)):
                raise ValueError
            if api_key is not None and (api_key in endpoint or api_key in url.path):
                raise ValueError
            if model is not None:
                _text(model)
            if required_first_tool is not None:
                _text(required_first_tool)
            if isinstance(timeout_s, bool) or not isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError
            if (
                isinstance(max_response_bytes, bool)
                or not isinstance(max_response_bytes, int)
                or max_response_bytes <= 0
            ):
                raise ValueError
        except (ValueError, TypeError, httpx.InvalidURL):
            pass
        else:
            self._output_limit_field = output_limit_field
            self._required_first_tool = required_first_tool
            self._endpoint = url
            self._model = model
            self._api_key = api_key
            self._timeout_s = timeout_s
            self._max_response_bytes = max_response_bytes
            self._entered = False
            headers = {"Accept": "application/json", "Content-Type": "application/json"}
            if api_key is not None:
                headers["Authorization"] = f"Bearer {api_key}"
            self._http = httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(timeout_s),
                follow_redirects=False,
                trust_env=False,
                transport=transport
                if transport is not None
                else httpx.AsyncHTTPTransport(retries=0, trust_env=False),
            )
            return
        raise ValueError("Invalid LLM gateway configuration.")

    @property
    def is_closed(self) -> bool:
        return self._http.is_closed

    async def __aenter__(self) -> Self:
        if self.is_closed or self._entered:
            raise RuntimeError("LLM client is closed or already entered.")
        self._entered = True
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Assembly closes only after all concurrent complete() calls have finished."""
        await self._http.aclose()
        self._entered = False

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str | None = None,
    ) -> LLMResponse:
        return await self._complete(messages, tools, model=model, max_output_tokens=None)

    async def complete_with_budget(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int,
    ) -> LLMResponse:
        if (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        return await self._complete(
            messages, tools, model=model, max_output_tokens=max_output_tokens
        )

    async def _complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str | None,
        max_output_tokens: int | None,
    ) -> LLMResponse:
        _cancel_checkpoint()
        if self.is_closed:
            raise _error("llm_unavailable", "LLM client is closed.")
        required_tool = (
            self._required_first_tool
            if tools and messages and messages[-1].role == MessageRole.USER
            else None
        )
        payload = self._serialize(
            messages, tools, model if model is not None else self._model, required_tool
        )
        if max_output_tokens is not None:
            data = json.loads(payload)
            data[self._output_limit_field] = max_output_tokens
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        problem: LLMError | None = None
        try:
            async with asyncio.timeout(self._timeout_s) as limit:
                # Incremental bounded HTTP reading is internal, not model streaming:
                # the outgoing request always has stream=false, and returns one result.
                async with self._http.stream("POST", self._endpoint, content=payload) as response:
                    body = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                        if len(body) + len(chunk) > self._max_response_bytes:
                            raise _error(
                                "llm_protocol_error", "Gateway response exceeds its size limit."
                            )
                        body.extend(chunk)
            _cancel_checkpoint()
            if limit.expired():
                raise TimeoutError
        except (TimeoutError, httpx.TimeoutException):
            problem = _error("llm_timeout", "LLM gateway request timed out.", retryable=True)
        except httpx.DecodingError:
            problem = _error("llm_protocol_error", "Gateway returned invalid encoded content.")
        except httpx.HTTPError:
            problem = _error("llm_unavailable", "LLM gateway request failed.", retryable=True)
        # Raise outside except blocks: raw HTTP exceptions may contain credentials.
        if problem is not None:
            raise problem
        if not 200 <= response.status_code < 300:
            raise self._http_error(response.status_code, bytes(body))
        completion = self._deserialize(bytes(body), response.headers.get("x-request-id"))
        if required_tool is not None and completion.finish_reason in (
            FinishReason.STOP,
            FinishReason.TOOL_CALLS,
        ):
            calls = completion.message.tool_calls
            if not calls or any(call.name != required_tool for call in calls):
                raise _error("required_tool_missing", "The model did not call the required tool.")
        return completion

    @staticmethod
    def _serialize(
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        model: str | None,
        required_tool: str | None = None,
    ) -> bytes:
        try:
            selected = _text(model)
            if not messages:
                raise ValueError("messages cannot be empty")
            validate_history(messages)
            wire: list[dict[str, JsonValue]] = []
            for message in messages:
                item: dict[str, JsonValue] = {
                    "role": message.role.value,
                    "content": message.content,
                }
                if message.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments_json,
                            },
                        }
                        for call in message.tool_calls
                    ]
                if message.role == MessageRole.TOOL:
                    item["tool_call_id"] = message.tool_call_id
                wire.append(item)
            payload: dict[str, JsonValue] = {
                "model": selected,
                "messages": cast("list[JsonValue]", wire),
                "stream": False,
                "n": 1,
            }
            if tools:
                definitions: list[JsonValue] = []
                names: set[str] = set()
                for tool in tools:
                    name = _text(tool.name)
                    _text(tool.description)
                    if name in names or not isinstance(tool.input_schema, Mapping):
                        raise ValueError("invalid tool definition")
                    names.add(name)
                    definitions.append(
                        {
                            "type": "function",
                            "function": {
                                "name": name,
                                "description": tool.description,
                                "parameters": deepcopy(dict(tool.input_schema)),
                            },
                        }
                    )
                payload["tools"] = definitions
                if required_tool is not None:
                    if required_tool not in names:
                        raise ValueError("required tool is not available")
                    payload["tool_choice"] = {
                        "type": "function",
                        "function": {"name": required_tool},
                    }
            return json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode("utf-8")
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass
        raise _error("llm_protocol_error", "Invalid LLM request data.")

    def _deserialize(self, body: bytes, header_request_id: str | None) -> LLMResponse:
        try:
            data = _object(_json(body))
            choices = data.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("expected exactly one completion")
            choice = _object(choices[0])
            if "index" in choice and (type(choice["index"]) is not int or choice["index"] != 0):
                raise ValueError("unexpected choice index")
            reason = _text(choice.get("finish_reason"))
            finish = {
                "stop": FinishReason.STOP,
                "tool_calls": FinishReason.TOOL_CALLS,
                "length": FinishReason.LENGTH,
                "content_filter": FinishReason.BLOCKED,
                "blocked": FinishReason.BLOCKED,
            }.get(reason, FinishReason.UNKNOWN)
            message = _object(choice.get("message"))
            if message.get("role") != "assistant" or message.get("function_call") is not None:
                raise ValueError("unsupported assistant message")
            raw_calls = message.get("tool_calls")
            if raw_calls is None:
                raw_calls = []
            if not isinstance(raw_calls, list):
                raise ValueError("invalid tool calls")
            calls: list[ToolCall] = []
            for raw in raw_calls:
                item = _object(raw)
                function = _object(item.get("function"))
                if item.get("type") != "function" or not isinstance(function.get("arguments"), str):
                    raise ValueError("invalid function tool call")
                calls.append(
                    ToolCall(
                        _text(item.get("id")),
                        _text(function.get("name")),
                        cast("str", function["arguments"]),
                    )
                )
            refusal = message.get("refusal")
            if refusal is not None:
                if not isinstance(refusal, str):
                    raise ValueError("invalid refusal")
                if refusal:
                    finish = FinishReason.BLOCKED
            if (finish == FinishReason.TOOL_CALLS) != bool(calls):
                raise ValueError("inconsistent tool calls and finish reason")
            content = message.get("content")
            if content is None and finish in (FinishReason.BLOCKED, FinishReason.LENGTH):
                content = ""
            if content is not None and not isinstance(content, str):
                raise ValueError("only text content is supported")
            result_message = Message(MessageRole.ASSISTANT, content, tuple(calls))
            usage = self._usage(data.get("usage"))
            response_id = data.get("id")
            if response_id is not None:
                _text(response_id)
            request_id = header_request_id or cast("str | None", response_id)
            if request_id is not None and self._api_key is not None and self._api_key in request_id:
                request_id = None
            return LLMResponse(result_message, finish, usage, request_id)
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass
        raise _error("llm_protocol_error", "Gateway returned an invalid completion.")

    @staticmethod
    def _usage(value: object) -> TokenUsage | None:
        if value is None:
            return None
        usage = _object(value)
        counts: list[int | None] = []
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            number = usage.get(name)
            if number is not None and (type(number) is not int or number < 0):
                raise ValueError("invalid usage count")
            counts.append(number)
        return TokenUsage(*counts)

    @staticmethod
    def _http_error(status: int, body: bytes) -> LLMError:
        identifiers: set[str] = set()
        try:
            error = _object(_object(_json(body)).get("error"))
            identifiers = {
                value for key in ("code", "type") if isinstance(value := error.get(key), str)
            }
        except (ValueError, TypeError, RecursionError):
            pass
        if status in (401, 403):
            return _error("authentication_error", "LLM gateway authentication failed.")
        if status == 402 or identifiers & {
            "budget_exceeded",
            "budget_limit_exceeded",
            "model_budget_exceeded",
            "insufficient_quota",
        }:
            return _error("budget_exceeded", "LLM gateway budget or quota was exceeded.")
        if "context_length_exceeded" in identifiers:
            return _error("context_limit", "LLM context limit was exceeded.")
        if status == 429:
            return _error("rate_limit", "LLM gateway rate limit was reached.", retryable=True)
        if status in (408, 504):
            return _error("llm_timeout", "LLM gateway request timed out.", retryable=True)
        if status >= 500:
            return _error("llm_unavailable", "LLM gateway is unavailable.", retryable=True)
        return _error("llm_request_rejected", "LLM gateway rejected the request.")
