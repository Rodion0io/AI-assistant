"""MCP SDK protocol through controlled memory/HTTP transports; no external services."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from typing import Any

import anyio
import httpx2
import pytest
from mcp import types
from mcp.client import Transport
from mcp.client._transport import TransportStreams
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.message import SessionMessage

from assistant.core import (
    AgentConfig,
    AgentRequest,
    AgentStatus,
    FinishReason,
    LLMResponse,
    Message,
    MessageRole,
    ShellPermission,
    ShellType,
    ToolCall,
    WorkspaceAccessError,
    WorkspaceBinding,
    WorkspaceWritePermission,
)
from assistant.core.agent import CoreAgent
from assistant.core.context import validate_history
from assistant.core.mcp import (
    MCPClient,
    MCPClientError,
    MCPServerConfig,
    MCPToolEffect,
    MCPToolPolicy,
    tool_name,
)
from assistant.core.tools import ToolDispatcher, ToolRegistry
from tests.core.fakes import FakeHistoryStore, ScriptedLLMClient

BINDING = WorkspaceBinding("task", "alice", "conversation")
REQUEST = AgentRequest("task", "alice", "conversation", "use the trusted MCP tool")


@pytest.fixture(autouse=True)
def no_host_processes_or_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("MCP test attempted a real network connection or host process")

    for name in (
        "socket.socket.connect",
        "subprocess.Popen",
        "os.system",
        "asyncio.create_subprocess_exec",
        "asyncio.create_subprocess_shell",
    ):
        monkeypatch.setattr(name, forbidden)


def remote(
    name: str = "echo", schema: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    return {
        "name": name,
        "description": "Remote untrusted description",
        "inputSchema": schema if schema is not None else {"type": "object"},
        **extra,
    }


def configuration(
    server_id: str = "one", *, permitted: bool = True, **extra: Any
) -> MCPServerConfig:
    return MCPServerConfig(
        server_id,
        BINDING,
        policies=(MCPToolPolicy("echo", MCPToolEffect.READ_ONLY),) if permitted else (),
        **extra,
    )


class MemoryServer:
    """Test-only protocol peer and stand-in for an isolated Harness transport."""

    def __init__(self) -> None:
        self.binding = BINDING
        self.messages: list[dict[str, Any]] = []
        self.pages: dict[str | None, dict[str, Any]] = {None: {"tools": [remote()]}}
        self.result: dict[str, Any] = {
            "content": [{"type": "text", "text": "hello"}],
            "isError": False,
        }
        self.version = "2025-11-25"
        self.capabilities: dict[str, Any] = {"tools": {"listChanged": True}}
        self.drop_method: str | None = None
        self.fail_method: str | None = None
        self.block_method: str | None = None
        self.closed = False
        self.started = asyncio.Event()
        self.ask_roots = False
        self.roots_answered = asyncio.Event()
        self.on_list: Any = None

    def response(self, message: dict[str, Any]) -> dict[str, Any] | None:
        self.messages.append(message)
        method = message.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": self.version,
                "capabilities": self.capabilities,
                "serverInfo": {"name": "test-server", "version": "test"},
                "instructions": "SERVER_INSTRUCTIONS_MUST_NOT_BECOME_SYSTEM",
            }
        elif method == "tools/list":
            if self.on_list is not None:
                self.on_list()
            result = deepcopy(self.pages[message.get("params", {}).get("cursor")])
        elif method == "tools/call":
            result = deepcopy(self.result)
        else:
            if message.get("id") == "roots-request":
                self.roots_answered.set()
            return None
        if method == self.fail_method:
            return {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32603, "message": "/host/secret transport failure"},
            }
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    def open(self, config: MCPServerConfig) -> Transport:
        return self.connection()

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[TransportStreams]:
        async with create_client_server_memory_streams() as (client, server):
            read, write = server

            async def serve() -> None:
                async for item in read:
                    if isinstance(item, Exception):
                        continue
                    message = item.message.model_dump(mode="json", by_alias=True, exclude_none=True)
                    if self.block_method is not None and message.get("method") == self.block_method:
                        self.messages.append(message)
                        self.started.set()
                        await asyncio.Event().wait()
                    if self.drop_method is not None and message.get("method") == self.drop_method:
                        self.messages.append(message)
                        await write.aclose()
                        return
                    answer = self.response(message)
                    if answer is not None:
                        response = (
                            types.JSONRPCError.model_validate(answer)
                            if "error" in answer
                            else types.JSONRPCResponse.model_validate(answer)
                        )
                        await write.send(SessionMessage(response))
                    if self.ask_roots and message.get("method") == "notifications/initialized":
                        await write.send(
                            SessionMessage(
                                types.JSONRPCRequest(
                                    jsonrpc="2.0",
                                    id="roots-request",
                                    method="roots/list",
                                )
                            )
                        )

            async with anyio.create_task_group() as group:
                group.start_soon(serve)
                try:
                    yield client
                finally:
                    group.cancel_scope.cancel()
                    self.closed = True


def client(server: MemoryServer, config: MCPServerConfig | None = None) -> MCPClient:
    config = config if config is not None else configuration()
    return MCPClient((config,), isolated_transports={config.server_id: server})


async def invoke(
    registry: ToolRegistry,
    *,
    allowed: bool = True,
    server_id: str = "one",
    remote_name: str = "echo",
    arguments: dict[str, Any] | None = None,
    request: AgentRequest = REQUEST,
) -> Any:
    name = tool_name(server_id, remote_name)
    return await ToolDispatcher(
        registry, AgentConfig("model", allowed_tool_names=(name,) if allowed else ())
    ).dispatch(
        ToolCall("call", name, json.dumps(arguments or {})),
        request,
        deadline=asyncio.get_running_loop().time() + 1,
    )


@pytest.mark.asyncio
async def test_real_sdk_initialize_list_call_and_close() -> None:
    server = MemoryServer()
    registry = ToolRegistry()
    async with client(server) as connection:
        tools = await connection.register_tools(registry)
        assert len(tools) == 1 and not registry.is_frozen
        assert (await invoke(registry)).ok
        assert server.messages[0]["method"] == "initialize"
        assert server.messages[0]["params"]["capabilities"] == {}
        assert server.messages[0]["params"]["protocolVersion"] == "2025-11-25"
        assert [message["method"] for message in server.messages if "method" in message] == [
            "initialize",
            "notifications/initialized",
            "tools/list",
            "tools/call",
        ]
    assert server.closed
    result = await invoke(registry)
    assert result.error.code == "mcp_closed"


@pytest.mark.asyncio
async def test_pagination_multiple_servers_and_snapshot_names() -> None:
    first, second = MemoryServer(), MemoryServer()
    first.pages = {
        None: {"tools": [remote()], "nextCursor": "next"},
        "next": {"tools": [remote("other")]},
    }
    configs = (configuration("one"), configuration("two"))
    registry = ToolRegistry()
    async with MCPClient(configs, isolated_transports={"one": first, "two": second}) as connection:
        tools = await connection.register_tools(registry)
        assert len({tool.definition.name for tool in tools}) == 3
        assert len(tool_name("one", "echo")) <= 64
        assert tool_name("one", "echo") != tool_name("two", "echo")
        assert (await invoke(registry, server_id="two")).ok
        assert [
            message.get("params", {}).get("cursor")
            for message in first.messages
            if message.get("method") == "tools/list"
        ] == [None, "next"]
    assert first.closed and second.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schema",
    [
        {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object"},
        {"type": "object", "properties": {"x": {"$ref": "https://example.invalid/schema"}}},
        {"type": "object", "properties": {"x": {"type": "string", "format": "unknown-format"}}},
        {"type": "not-a-real-type"},
    ],
)
async def test_unsupported_schemas_fail_before_publication(schema: dict[str, Any]) -> None:
    server = MemoryServer()
    server.pages[None] = {"tools": [remote("first"), remote(schema=schema)]}
    registry = ToolRegistry()
    async with client(server) as connection:
        with pytest.raises(MCPClientError) as caught:
            await connection.register_tools(registry)
        assert caught.value.error.code == "mcp_schema_unsupported"
        assert registry.get(tool_name("one", "first")) is None


@pytest.mark.asyncio
async def test_nested_schema_local_refs_and_copying_are_preserved() -> None:
    schema = {
        "type": "object",
        "$defs": {"item": {"type": "integer", "minimum": 2}},
        "properties": {"items": {"type": "array", "items": {"$ref": "#/$defs/item"}}},
        "required": ["items"],
        "additionalProperties": False,
    }
    server = MemoryServer()
    server.pages[None] = {"tools": [remote(schema=schema)]}
    registry = ToolRegistry()
    async with client(server) as connection:
        tools = await connection.register_tools(registry)
        assert tools[0].definition.input_schema == schema
        returned = tools[0].definition.input_schema
        required = returned["required"]
        assert isinstance(required, list)
        required.clear()
        assert tools[0].definition.input_schema == schema
        result = await invoke(registry, arguments={"items": [1]})
        assert result.error.code == "invalid_arguments"
        assert (await invoke(registry, arguments={"items": [2]})).ok
        assert sum(m.get("method") == "tools/call" for m in server.messages) == 1


@pytest.mark.asyncio
async def test_output_schema_text_structured_and_is_error() -> None:
    server = MemoryServer()
    server.pages[None] = {
        "tools": [
            remote(
                outputSchema={
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                }
            )
        ]
    }
    server.result["structuredContent"] = {"count": 2}
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        result = await invoke(registry)
        assert result.ok and json.loads(result.content)["structuredContent"] == {"count": 2}
        server.result["structuredContent"] = {"count": "invalid"}
        assert (await invoke(registry)).error.code == "mcp_result_invalid"
        server.result["isError"] = True
        failure = await invoke(registry)
        assert failure.error.code == "mcp_tool_error" and "hello" in failure.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        [{"type": "image", "data": "AA==", "mimeType": "image/png"}],
        [{"type": "resource_link", "name": "remote", "uri": "https://example.invalid"}],
    ],
)
async def test_unsupported_result_types_are_not_silently_discarded(
    content: list[dict[str, Any]],
) -> None:
    server = MemoryServer()
    server.result["content"] = content
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        assert (await invoke(registry)).error.code == "mcp_result_unsupported"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed,permitted,expected",
    [(False, True, "tool_not_allowed"), (True, False, "mcp_not_allowed")],
)
async def test_discovery_and_annotations_do_not_grant_execution(
    allowed: bool, permitted: bool, expected: str
) -> None:
    server = MemoryServer()
    server.pages[None] = {"tools": [remote(annotations={"readOnlyHint": True})]}
    registry = ToolRegistry()
    async with client(server, configuration(permitted=permitted)) as connection:
        await connection.register_tools(registry)
        assert (await invoke(registry, allowed=allowed)).error.code == expected
        assert not any(m.get("method") == "tools/call" for m in server.messages)


@pytest.mark.asyncio
async def test_workspace_shell_effects_cannot_bypass_existing_grants() -> None:
    for effect in (
        MCPToolEffect.WORKSPACE_READ,
        MCPToolEffect.WORKSPACE_WRITE,
        MCPToolEffect.SHELL,
    ):
        server = MemoryServer()
        policy = MCPToolPolicy(
            "echo",
            effect,
            write_permission=WorkspaceWritePermission(BINDING, ("a.txt",)),
            shell_permission=ShellPermission(BINDING, (ShellType.BASH,), (".",)),
        )
        config = configuration(permitted=False)
        config = replace(config, policies=(policy,))
        registry = ToolRegistry()
        async with client(server, config) as connection:
            await connection.register_tools(registry)
            assert (await invoke(registry)).error.code == "mcp_not_allowed"
            assert not any(m.get("method") == "tools/call" for m in server.messages)


@pytest.mark.asyncio
async def test_binding_and_frozen_registry_reject_before_requests() -> None:
    server = MemoryServer()
    registry = ToolRegistry()
    async with client(server) as connection:
        registry.freeze()
        with pytest.raises(RuntimeError):
            await connection.register_tools(registry)
        assert not any(m.get("method") == "tools/list" for m in server.messages)
    server = MemoryServer()
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        with pytest.raises(WorkspaceAccessError):
            await invoke(registry, request=replace(REQUEST, user_id="other"))
        assert not any(m.get("method") == "tools/call" for m in server.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["duplicate", "cursor", "protocol", "capabilities"])
async def test_conflicts_and_bad_negotiation(failure: str) -> None:
    server = MemoryServer()
    if failure == "duplicate":
        server.pages[None] = {"tools": [remote(), remote()]}
    elif failure == "cursor":
        server.pages = {
            None: {"tools": [], "nextCursor": "repeat"},
            "repeat": {"tools": [], "nextCursor": "repeat"},
        }
    elif failure == "protocol":
        server.version = "2024-11-05"
    else:
        server.capabilities = {}
    with pytest.raises(MCPClientError):
        async with client(server) as connection:
            await connection.register_tools(ToolRegistry())
    assert server.closed


@pytest.mark.asyncio
async def test_protocol_errors_are_safe_and_not_retried() -> None:
    server = MemoryServer()
    server.fail_method = "tools/call"
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        result = await invoke(registry)
        assert result.error.code == "mcp_protocol_error"
        assert "secret" not in repr(result)
        assert sum(m.get("method") == "tools/call" for m in server.messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["initialize", "tools/list", "tools/call"])
async def test_bounded_timeout_each_stage(method: str) -> None:
    server = MemoryServer()
    server.block_method = method
    config = configuration(connect_timeout_s=0.02, discovery_timeout_s=0.02, call_timeout_s=0.02)
    if method == "initialize":
        with pytest.raises(MCPClientError) as caught:
            async with client(server, config):
                pytest.fail("Connection timeout was ignored")
        assert caught.value.error.code == "mcp_timeout"
    else:
        async with client(server, config) as connection:
            registry = ToolRegistry()
            if method == "tools/list":
                with pytest.raises(MCPClientError) as caught:
                    await connection.register_tools(registry)
                assert caught.value.error.code == "mcp_timeout"
            else:
                await connection.register_tools(registry)
                result = await invoke(registry)
                assert result.error.code == "mcp_timeout"
                assert sum(m.get("method") == method for m in server.messages) == 1
    assert server.closed


@pytest.mark.asyncio
async def test_call_cancel_does_not_repeat_and_session_closes() -> None:
    server = MemoryServer()
    server.block_method = "tools/call"
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        task = asyncio.create_task(invoke(registry))
        await asyncio.wait_for(server.started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sum(m.get("method") == "tools/call" for m in server.messages) == 1
    assert server.closed


@pytest.mark.asyncio
async def test_server_requests_have_no_roots_or_sampling_permissions() -> None:
    server = MemoryServer()
    server.ask_roots = True
    async with client(server):
        await asyncio.wait_for(server.roots_answered.wait(), 1)
        answer = next(m for m in server.messages if m.get("id") == "roots-request")
        assert "error" in answer
        assert server.messages[0]["params"]["capabilities"] == {}


@pytest.mark.asyncio
async def test_agent_loop_and_untrusted_descriptions_results() -> None:
    server = MemoryServer()
    registry = ToolRegistry()
    name = tool_name("one", "echo")
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("call", name, "{}"),)),
                FinishReason.TOOL_CALLS,
            ),
            LLMResponse(Message(MessageRole.ASSISTANT, "done"), FinishReason.STOP),
        ]
    )
    history = FakeHistoryStore()
    async with client(server) as connection:
        await connection.register_tools(registry)
        result = await CoreAgent(
            config=AgentConfig("model", instructions="TRUSTED", allowed_tool_names=(name,)),
            llm_client=llm,
            history_store=history,
            tool_registry=registry,
        ).run(REQUEST)
        assert result.status == AgentStatus.COMPLETED
        assert "hello" in repr(llm.requests[1][0])
        assert "SERVER_INSTRUCTIONS_MUST_NOT_BECOME_SYSTEM" not in repr(llm.requests)
        validate_history(history.commits[REQUEST.task_id][1])


@pytest.mark.asyncio
@pytest.mark.parametrize("sse", [False, True])
@pytest.mark.parametrize("mixed_case", [False, True])
async def test_streamable_http_sdk_with_mock_transport_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
    sse: bool,
    mixed_case: bool,
) -> None:
    server = MemoryServer()
    requests: list[httpx2.Request] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        assert request.url == httpx2.URL("https://mcp.invalid/mcp")
        assert request.headers["authorization"] == "Bearer private-token-value"
        if request.method == "DELETE":
            return httpx2.Response(200)
        if request.method == "GET":
            return httpx2.Response(405)
        message = json.loads(await request.aread())
        answer = server.response(message)
        if answer is None:
            return httpx2.Response(202)
        if sse:
            return httpx2.Response(
                200,
                content=("event: message\ndata: " + json.dumps(answer) + "\n\n").encode(),
                headers={
                    "content-type": "Text/Event-Stream; charset=utf-8"
                    if mixed_case
                    else "text/event-stream",
                    "mcp-session-id": "session",
                },
            )
        return httpx2.Response(
            200,
            json=answer,
            headers={
                "mcp-session-id": "session",
                "content-type": "Application/JSON; charset=utf-8"
                if mixed_case
                else "application/json",
            },
        )

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **kwargs: httpx2.MockTransport(handle))
    config = configuration(endpoint="https://mcp.invalid/mcp", bearer_token="private-token-value")
    assert "private-token-value" not in repr(config)
    registry = ToolRegistry()
    async with MCPClient((config,)) as connection:
        await connection.register_tools(registry)
        assert (await invoke(registry)).ok
        server.result["content"][0]["text"] = "private-token-value"
        result = await invoke(registry)
        assert result.error.code == "mcp_protocol_error" and "private-token-value" not in repr(
            result
        )
    assert any(request.method == "DELETE" for request in requests)
    assert all(
        request.headers.get("mcp-protocol-version") == "2025-11-25"
        for request in requests
        if request.method == "POST" and b'"initialize"' not in request.content
    )


def test_configuration_conflicts_stdio_and_permission_scopes() -> None:
    with pytest.raises(ValueError):
        MCPClient((configuration(),))
    with pytest.raises(ValueError):
        MCPClient((configuration(), configuration()), isolated_transports={"one": MemoryServer()})
    with pytest.raises(ValueError):
        configuration(endpoint="https://user:secret@example.invalid/mcp")
    with pytest.raises(ValueError):
        configuration(endpoint="https://example.invalid/mcp?token=secret")


@pytest.mark.asyncio
async def test_registry_collision_rejected_without_partial_publish() -> None:
    first, second = MemoryServer(), MemoryServer()
    second.pages[None] = {"tools": [remote("new"), remote()]}
    registry = ToolRegistry()
    async with client(first) as connection:
        await connection.register_tools(registry)
        async with client(second) as other:
            with pytest.raises(ValueError):
                await other.register_tools(registry)
            assert registry.get(tool_name("one", "new")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["pages", "tools", "schema", "result", "output_schema"])
async def test_mcp_limits_and_output_schema_policy(case: str) -> None:
    server = MemoryServer()
    config = configuration()
    if case == "pages":
        config = replace(config, max_pages=1)
        server.pages[None]["nextCursor"] = "later"
    elif case == "tools":
        config = replace(config, max_tools=1)
        server.pages[None]["tools"].append(remote("extra"))
    elif case == "schema":
        config = replace(config, max_schema_chars=1)
    elif case == "result":
        config = replace(config, max_result_chars=1)
    else:
        server.pages[None]["tools"][0]["outputSchema"] = {
            "type": "object",
            "$ref": "https://example.invalid/schema",
        }
    async with client(server, config) as connection:
        registry = ToolRegistry()
        if case == "result":
            await connection.register_tools(registry)
            assert (await invoke(registry)).error.code == "mcp_limit"
        else:
            with pytest.raises(MCPClientError):
                await connection.register_tools(registry)
            assert registry.get(tool_name("one", "echo")) is None


@pytest.mark.asyncio
async def test_modern_input_required_result_is_not_replayed() -> None:
    server = MemoryServer()
    server.result = {
        "resultType": "input_required",
        "content": [],
        "inputRequests": {"ask": {"method": "roots/list"}},
    }
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        result = await invoke(registry)
        assert not result.ok
        assert sum(m.get("method") == "tools/call" for m in server.messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["initialize", "tools/list"])
async def test_transport_unavailable_and_discovery_errors_release_resources(stage: str) -> None:
    server = MemoryServer()
    server.fail_method = stage
    with pytest.raises(MCPClientError):
        async with client(server) as connection:
            await connection.register_tools(ToolRegistry())
    assert server.closed


@pytest.mark.asyncio
async def test_connection_cancel_unwinds_same_task() -> None:
    server = MemoryServer()
    server.block_method = "initialize"

    async def own_connection() -> None:
        async with client(server):
            pytest.fail("Cancelled connection became active")

    task = asyncio.create_task(own_connection())
    await asyncio.wait_for(server.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert server.closed


@pytest.mark.asyncio
async def test_sdk_logging_payload_suppressed_only_in_mcp_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    logger = logging.getLogger("mcp.client.streamable_http")
    server = MemoryServer()
    with caplog.at_level(logging.WARNING):
        async with client(server):
            logger.warning("sensitive-token /host/secret")
        assert "sensitive-token" not in caplog.text and "payload suppressed" in caplog.text
        logger.warning("outside-mcp-diagnostic")
        assert "outside-mcp-diagnostic" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["redirect", "oversized"])
async def test_http_redirects_and_oversized_json_are_rejected(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx2.Request] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if case == "redirect":
            return httpx2.Response(307, headers={"location": "https://evil.invalid/mcp"})
        return httpx2.Response(
            200, content=b"x" * 1024, headers={"content-type": "application/json"}
        )

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **kwargs: httpx2.MockTransport(handle))
    config = configuration(
        endpoint="https://mcp.invalid/mcp",
        connect_timeout_s=0.03,
        call_timeout_s=0.03,
        max_wire_bytes=128,
    )
    with pytest.raises(MCPClientError):
        async with MCPClient((config,)):
            pytest.fail("Invalid HTTP connection succeeded")
    assert all(request.url.host == "mcp.invalid" for request in seen)


@pytest.mark.asyncio
async def test_transport_disconnect_has_unknown_outcome_without_retry() -> None:
    server = MemoryServer()
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        server.drop_method = "tools/call"
        result = await invoke(registry)
        assert result.error.code == "mcp_call_failed"
        assert sum(m.get("method") == "tools/call" for m in server.messages) == 1
    assert server.closed


@pytest.mark.asyncio
async def test_isolated_transport_cannot_be_rebound_after_discovery() -> None:
    server = MemoryServer()
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        server.binding = replace(BINDING, user_id="other")
        with pytest.raises(WorkspaceAccessError):
            await invoke(registry)
        assert not any(m.get("method") == "tools/call" for m in server.messages)


@pytest.mark.asyncio
async def test_hashed_name_collision_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    server = MemoryServer()
    server.pages[None] = {"tools": [remote("first"), remote("second")]}
    monkeypatch.setattr(
        "assistant.core.mcp.client.tool_name", lambda server_id, name: "forced_collision"
    )
    async with client(server) as connection:
        with pytest.raises(MCPClientError) as caught:
            await connection.register_tools(ToolRegistry())
        assert caught.value.error.code == "mcp_name_conflict"


@pytest.mark.asyncio
async def test_outgoing_arguments_are_bounded_before_call() -> None:
    server = MemoryServer()
    config = configuration(max_wire_bytes=1024)
    registry = ToolRegistry()
    async with client(server, config) as connection:
        await connection.register_tools(registry)
        result = await invoke(registry, arguments={"large": "x" * 2000})
        assert result.error.code == "mcp_limit"
        assert not any(m.get("method") == "tools/call" for m in server.messages)


@pytest.mark.asyncio
async def test_non_object_structured_result_is_a_protocol_failure() -> None:
    server = MemoryServer()
    server.result["structuredContent"] = 42
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        result = await invoke(registry)
        assert result.error.code == "mcp_protocol_error"


@pytest.mark.asyncio
async def test_discovery_cancellation_closes_connection() -> None:
    server = MemoryServer()
    server.block_method = "tools/list"

    async def own_connection() -> None:
        async with client(server) as connection:
            await connection.register_tools(ToolRegistry())

    task = asyncio.create_task(own_connection())
    await asyncio.wait_for(server.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert server.closed


@pytest.mark.asyncio
async def test_close_failure_is_safe_and_does_not_leave_client_active() -> None:
    class BadCloseServer(MemoryServer):
        @asynccontextmanager
        async def connection(self) -> AsyncIterator[TransportStreams]:
            async with super().connection() as streams:
                yield streams
            raise RuntimeError("/host/private-close-detail")

    server = BadCloseServer()
    registry = ToolRegistry()
    connection = client(server)
    with pytest.raises(MCPClientError) as caught:
        async with connection:
            await connection.register_tools(registry)
    assert caught.value.error.code == "mcp_close_failed"
    assert "private" not in str(caught.value) and server.closed
    assert (await invoke(registry)).error.code == "mcp_closed"


@pytest.mark.asyncio
async def test_external_action_requires_explicit_trusted_policy_and_allowlist() -> None:
    server = MemoryServer()
    server.pages[None] = {"tools": [remote(annotations={"destructiveHint": True})]}
    config = replace(
        configuration(permitted=False), policies=(MCPToolPolicy("echo", MCPToolEffect.EXTERNAL),)
    )
    registry = ToolRegistry()
    async with client(server, config) as connection:
        await connection.register_tools(registry)
        assert (await invoke(registry, allowed=False)).error.code == "tool_not_allowed"
        assert (await invoke(registry)).ok
        assert sum(message.get("method") == "tools/call" for message in server.messages) == 1


@pytest.mark.asyncio
async def test_binding_change_during_discovery_cannot_publish_metadata() -> None:
    server = MemoryServer()
    registry = ToolRegistry()

    def rebind() -> None:
        server.binding = replace(BINDING, user_id="other")

    server.on_list = rebind
    async with client(server) as connection:
        with pytest.raises(WorkspaceAccessError):
            await connection.register_tools(registry)
        assert registry.get(tool_name("one", "echo")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type",
    [
        "application/json",
        "Application/JSON",
        "application/json; charset=utf-8",
        "APPLICATION/JSON; Charset=UTF-8",
    ],
)
@pytest.mark.parametrize("oversized", [False, True])
async def test_http_json_body_limit_before_accumulation(
    content_type: str,
    oversized: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from assistant.core.mcp.transports import _BoundedHTTPTransport

    class Chunks(httpx2.AsyncByteStream):
        def __init__(self) -> None:
            self.consumed = 0
            self.closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            chunks = (b'{"ok":', b"true}", b" " * 32, b"must not be read")
            for chunk in chunks if oversized else chunks[:2]:
                self.consumed += 1
                yield chunk

        async def aclose(self) -> None:
            self.closed = True

    stream = Chunks()

    async def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=stream, headers={"content-type": content_type})

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", lambda **kwargs: httpx2.MockTransport(handle))
    async with httpx2.AsyncClient(transport=_BoundedHTTPTransport(16)) as client:
        async with client.stream("POST", "https://memory.invalid/mcp") as response:
            if oversized:
                with pytest.raises(ValueError, match="exceeds its limit"):
                    await response.aread()
                assert stream.consumed == 3  # Stop before consuming the remaining stream.
            else:
                assert await response.aread() == b'{"ok":true}'
    assert stream.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [False, True])
async def test_mcp_rejects_unsafe_schema_before_publication(output: bool) -> None:
    server = MemoryServer()
    field = "outputSchema" if output else "inputSchema"
    server.pages[None]["tools"][0][field] = {
        "type": "object",
        "properties": {"text": {"pattern": "^(a+)+$"}},
    }
    registry = ToolRegistry()
    async with client(server) as connection:
        with pytest.raises(MCPClientError) as caught:
            await connection.register_tools(registry)
        assert caught.value.error.code == "mcp_schema_unsupported"
    assert registry.get(tool_name("one", "echo")) is None


@pytest.mark.asyncio
async def test_mcp_output_validation_work_limit_has_no_retry() -> None:
    server = MemoryServer()
    server.pages[None]["tools"][0]["outputSchema"] = {
        "type": "object",
        "properties": {"values": {"uniqueItems": True}},
    }
    server.result["structuredContent"] = {"values": list(range(256))}
    registry = ToolRegistry()
    async with client(server) as connection:
        await connection.register_tools(registry)
        result = await invoke(registry)
    assert result.error.code == "mcp_result_invalid"
    assert sum(m.get("method") == "tools/call" for m in server.messages) == 1


@pytest.mark.asyncio
async def test_mcp_staging_validation_yields_between_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from assistant.core.tools import registry as implementation

    server = MemoryServer()
    server.pages[None]["tools"] = [remote(f"tool{i}") for i in range(8)]
    original = implementation._compile_schema
    ticks = 0
    running = True
    observed: list[int] = []

    def compile_schema(schema: Any) -> Any:
        observed.append(ticks)
        return original(schema)

    async def heartbeat() -> None:
        nonlocal ticks
        while running:
            ticks += 1
            await asyncio.sleep(0)

    monkeypatch.setattr(implementation, "_compile_schema", compile_schema)
    task = asyncio.create_task(heartbeat())
    try:
        async with client(server) as connection:
            tools = await connection.register_tools(ToolRegistry())
            assert len(tools) == 8
        assert len(set(observed[:8])) == 8
    finally:
        running = False
        await task
