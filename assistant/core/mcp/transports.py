"""SDK transports: strict Streamable HTTP and an isolated-stream contract for Harness."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

import anyio
import httpx2
from mcp import types
from mcp.client import Transport
from mcp.client._transport import TransportStreams
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.message import SessionMessage

from ..contracts import WorkspaceBinding
from .config import MCPServerConfig


class IsolatedMCPTransport(Protocol):
    @property
    def binding(self) -> WorkspaceBinding: ...

    def open(self, config: MCPServerConfig) -> Transport:
        """Provide SDK-compatible read/write SessionMessage streams inside isolation.

        Harness owns process startup/termination, UTF-8 JSON-line framing for
        stdio, bounded input/output and ACL enforcement. Never host subprocesses.
        Enter/exit must occur in the same task and cancellation must be cooperative.
        No server commands or credentials come from the model.
        """
        ...


@asynccontextmanager
async def guarded_transport(
    transport: Transport, max_message_bytes: int
) -> AsyncIterator[TransportStreams]:
    """Reject unsupported envelopes before the SDK projects them to legacy types."""
    async with transport as (read, write):
        send, receive = anyio.create_memory_object_stream[SessionMessage | Exception](1)

        async def pump() -> None:
            async with send:
                async for item in read:
                    if isinstance(item, Exception):
                        # Infrastructure exception text never leaves this dependency boundary.
                        await send.send(ValueError("MCP transport failed"))
                        continue
                    message = item.message
                    invalid = (
                        len(message.model_dump_json(by_alias=True).encode("utf-8"))
                        > max_message_bytes
                    )
                    if isinstance(message, types.JSONRPCResponse):
                        invalid = invalid or message.result.get("resultType") not in (
                            None,
                            "complete",
                        )
                        if invalid:
                            item = SessionMessage(
                                types.JSONRPCError(
                                    jsonrpc="2.0",
                                    id=message.id,
                                    error=types.ErrorData(
                                        code=-32600, message="Unsupported MCP result envelope"
                                    ),
                                )
                            )
                    elif invalid:
                        await send.send(ValueError("MCP message limit"))
                        continue
                    await send.send(item)

        async with receive, anyio.create_task_group() as group:
            group.start_soon(pump)
            try:
                yield receive, write
            finally:
                group.cancel_scope.cancel()


class _BoundedStream(httpx2.AsyncByteStream):
    def __init__(self, response: httpx2.Response, maximum: int) -> None:
        self.response = response
        self.maximum = maximum

    async def __aiter__(self) -> AsyncIterator[bytes]:
        size = 0
        async for chunk in self.response.aiter_raw():
            size += len(chunk)
            if size > self.maximum:
                raise ValueError("MCP JSON response exceeds its limit")
            yield chunk

    async def aclose(self) -> None:
        await self.response.aclose()


class _BoundedHTTPTransport(httpx2.AsyncBaseTransport):
    def __init__(self, maximum: int) -> None:
        self._inner = httpx2.AsyncHTTPTransport(retries=0, trust_env=False)
        self._maximum = maximum

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await self._inner.handle_async_request(request)
        # Mirror the pinned SDK's JSON dispatch, including case and parameters.
        # SSE remains event-bounded by the SDK rather than capped as a whole stream.
        if response.headers.get("content-type", "").lower().startswith("application/json"):
            if response.is_stream_consumed:
                if len(response.content) > self._maximum:
                    await response.aclose()
                    raise ValueError("MCP JSON response exceeds its limit")
                return response
            return httpx2.Response(
                response.status_code,
                headers=response.headers,
                stream=_BoundedStream(response, self._maximum),
                extensions=response.extensions,
            )
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


@asynccontextmanager
async def http_transport(config: MCPServerConfig) -> AsyncIterator[Transport]:
    assert config.endpoint is not None
    endpoint = config.endpoint

    async def restrict_request(request: httpx2.Request) -> None:
        if request.url != httpx2.URL(endpoint) or request.method not in (
            "POST",
            "GET",
            "DELETE",
        ):
            raise ValueError("MCP request outside configured endpoint")

    async def restrict_response(response: httpx2.Response) -> None:
        if 300 <= response.status_code < 400:
            raise ValueError("MCP redirects are disabled")
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise ValueError("Compressed MCP responses are outside the bounded transport profile")

    headers = {"Accept-Encoding": "identity"}
    if config.bearer_token:
        headers["Authorization"] = f"Bearer {config.bearer_token}"
    async with httpx2.AsyncClient(
        headers=headers,
        trust_env=False,
        follow_redirects=False,
        timeout=httpx2.Timeout(config.call_timeout_s),
        transport=_BoundedHTTPTransport(config.max_wire_bytes),
        event_hooks={"request": [restrict_request], "response": [restrict_response]},
    ) as client:
        yield streamable_http_client(
            config.endpoint, http_client=client, max_sse_event_size=config.max_wire_bytes
        )
