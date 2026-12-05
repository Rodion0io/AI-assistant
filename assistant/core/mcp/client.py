"""Per-run MCP connections and Tool adapters; SDK owns only protocol/transport."""

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from contextvars import ContextVar, Token
from copy import deepcopy
from types import TracebackType
from typing import cast

from mcp import Client, types
from mcp.client import Transport
from mcp.shared.exceptions import MCPError as SDKError
from pydantic import ValidationError

from ..contracts import (
    JsonValue,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolExecutionError,
    ToolResult,
    WorkspaceAccessError,
    WorkspaceBinding,
)
from ..tools.registry import ToolRegistry, _compile_schema
from .config import MCPServerConfig, MCPToolEffect
from .transports import IsolatedMCPTransport, guarded_transport, http_transport

PROTOCOL_VERSIONS = ("2025-11-25",)
_ERRORS = {
    "mcp_connection_failed": "MCP connection could not be established.",
    "mcp_protocol_error": "Invalid MCP response; a call may have an unknown external outcome.",
    "mcp_name_conflict": "MCP tool identities conflict; nothing was registered.",
    "mcp_discovery_failed": "MCP tools could not be discovered.",
    "mcp_schema_unsupported": "MCP schema is incompatible with the local JSON Schema policy.",
    "mcp_limit": "MCP limit reached; if a tool was called, external effects may have occurred.",
    "mcp_not_allowed": "MCP invocation has no matching trusted policy.",
    "mcp_closed": "MCP connection is not active.",
    "mcp_timeout": "MCP operation timed out; a tool's external outcome may be unknown.",
    "mcp_call_failed": "MCP invocation failed; its external outcome may be unknown.",
    "mcp_tool_error": "MCP tool reported an execution error; partial effects are possible.",
    "mcp_result_unsupported": "MCP result type is unsupported; external effects may have occurred.",
    "mcp_result_invalid": "MCP output schema violation; external effects may have occurred.",
    "mcp_close_failed": "MCP connection cleanup did not complete successfully.",
}


class MCPClientError(ToolExecutionError):
    def __init__(self, code: str) -> None:
        super().__init__(OperationError(code, _ERRORS[code]))


def tool_name(server_id: str, remote_name: str) -> str:
    return f"mcp_{server_id}__{hashlib.sha256(remote_name.encode()).hexdigest()[:24]}"


_IN_MCP: ContextVar[bool] = ContextVar("core_mcp_diagnostics", default=False)


class _DiagnosticFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # SDK stream logging includes raw messages/session IDs, including on parse errors.
        if not _IN_MCP.get():
            return True
        record.msg = "MCP dependency diagnostic (payload suppressed)"
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


def _protect_dependency_logs() -> None:
    for name in tuple(logging.Logger.manager.loggerDict):
        if name == "mcp" or name.startswith(("mcp.", "httpx2", "httpcore2")):
            logger = logging.getLogger(name)
            if not any(isinstance(item, _DiagnosticFilter) for item in logger.filters):
                logger.addFilter(_DiagnosticFilter())


async def _ignore_message(message: object) -> None:
    pass


class MCPClient:
    """One connection per configured server, for one WorkspaceBinding and run.

    Assembly enters this object, registers tools before freeze, runs the agent,
    then exits in the same task. No automatic reconnects or calls after closure.
    """

    def __init__(
        self,
        configs: Sequence[MCPServerConfig],
        *,
        isolated_transports: Mapping[str, IsolatedMCPTransport] | None = None,
    ) -> None:
        self.configs = tuple(configs)
        if len(self.configs) > 16 or len({config.server_id for config in self.configs}) != len(
            self.configs
        ):
            raise ValueError("Configure at most sixteen unique MCP servers")
        if self.configs and any(
            config.binding != self.configs[0].binding for config in self.configs
        ):
            raise ValueError("MCP servers must belong to the same run")
        self._isolated = dict(isolated_transports or {})
        if set(self._isolated) - {config.server_id for config in self.configs}:
            raise ValueError("Transport has no corresponding trusted server configuration")
        for config in self.configs:
            transport = self._isolated.get(config.server_id)
            if config.endpoint is None and transport is None:
                raise ValueError("stdio requires an isolated Harness transport")
            if config.endpoint is not None and transport is not None:
                raise ValueError(
                    "Do not override a configured HTTP endpoint with another transport"
                )
            if transport is not None and transport.binding != config.binding:
                raise ValueError("Isolated transport belongs to a different run")
        self._clients: dict[str, Client] = {}
        self._stack: AsyncExitStack | None = None
        self._entered = False
        self._active = False
        self._tools: tuple[MCPTool, ...] | None = None
        self._owner: asyncio.Task[object] | None = None
        self._logging_token: Token[bool] | None = None

    def _check_transport_binding(self, config: MCPServerConfig) -> None:
        provider = self._isolated.get(config.server_id)
        if provider is not None:
            try:
                matches = provider.binding == config.binding
            except Exception:
                matches = False
            if not matches:
                raise WorkspaceAccessError(
                    OperationError(
                        "workspace_scope_mismatch", "MCP transport is not available in this run."
                    )
                )

    async def __aenter__(self) -> "MCPClient":
        if self._entered:
            raise ValueError("MCPClient cannot be reused")
        self._entered = True
        self._owner = asyncio.current_task()
        stack = AsyncExitStack()
        self._stack = stack
        _protect_dependency_logs()
        self._logging_token = _IN_MCP.set(True)
        try:
            for config in self.configs:
                async with asyncio.timeout(config.connect_timeout_s):
                    if config.endpoint is None:
                        provider = self._isolated[config.server_id]
                        self._check_transport_binding(config)
                        transport: Transport = provider.open(config)
                    else:
                        transport = await stack.enter_async_context(http_transport(config))
                    _protect_dependency_logs()
                    client = Client(
                        guarded_transport(transport, config.max_wire_bytes),
                        mode="legacy",
                        cache=None,
                        read_timeout_seconds=config.call_timeout_s,
                        message_handler=_ignore_message,
                    )
                    await stack.enter_async_context(client)
                    self._check_transport_binding(config)
                    if (
                        client.protocol_version not in PROTOCOL_VERSIONS
                        or client.server_capabilities.tools is None
                    ):
                        raise MCPClientError("mcp_protocol_error")
                    self._clients[config.server_id] = client
            self._active = True
            return self
        except BaseException as exc:
            try:
                await self._close(type(exc), exc, exc.__traceback__)
            finally:
                self._reset_logging()
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, (MCPClientError, WorkspaceAccessError)):
                raise
            if isinstance(exc, TimeoutError):
                raise MCPClientError("mcp_timeout") from None
            raise MCPClientError("mcp_connection_failed") from None

    def _reset_logging(self) -> None:
        if self._logging_token is not None:
            _IN_MCP.reset(self._logging_token)
            self._logging_token = None

    def _reject_credentials(self, value: str) -> None:
        if any(config.bearer_token and config.bearer_token in value for config in self.configs):
            raise MCPClientError("mcp_protocol_error")

    async def _close(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._active = False
        if self._stack is not None:
            stack, self._stack = self._stack, None
            try:
                # SDK cancel scopes must exit in the task that entered them; no shield-created task.
                async with asyncio.timeout(sum(c.close_timeout_s for c in self.configs) or 5):
                    await stack.__aexit__(exc_type, exc, tb)
            except asyncio.CancelledError:
                raise
            except Exception:
                if exc is None:
                    raise MCPClientError("mcp_close_failed") from None
            finally:
                self._clients.clear()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if asyncio.current_task() is not self._owner:
            raise ValueError("MCPClient must exit in its owning task")
        try:
            await self._close(exc_type, exc, tb)
        finally:
            self._reset_logging()

    async def register_tools(self, registry: ToolRegistry) -> tuple["MCPTool", ...]:
        if registry.is_frozen:
            raise RuntimeError("Discover MCP tools before freezing the registry")
        if not self._active:
            raise MCPClientError("mcp_closed")
        if self._tools is None:
            tools: list[MCPTool] = []
            try:
                for config in self.configs:
                    async with asyncio.timeout(config.discovery_timeout_s):
                        cursor: str | None = None
                        cursors: set[str] = set()
                        names: set[str] = set()
                        for _ in range(config.max_pages):
                            self._check_transport_binding(config)
                            page = await self._clients[config.server_id].session.send_request(
                                types.ListToolsRequest(
                                    params=types.PaginatedRequestParams(cursor=cursor)
                                ),
                                types.ListToolsResult,
                            )
                            self._check_transport_binding(config)
                            for remote in page.tools:
                                await asyncio.sleep(0)
                                self._check_transport_binding(config)
                                if remote.name in names:
                                    raise MCPClientError("mcp_name_conflict")
                                names.add(remote.name)
                                if len(names) > config.max_tools:
                                    raise MCPClientError("mcp_limit")
                                tools.append(MCPTool(self, config, remote))
                            cursor = page.next_cursor
                            if cursor is None:
                                break
                            if cursor in cursors or len(cursor) > 4096:
                                raise MCPClientError("mcp_limit")
                            cursors.add(cursor)
                        else:
                            raise MCPClientError("mcp_limit")
                native_names = [tool._definition.name for tool in tools]
                if len(set(native_names)) != len(native_names):
                    raise MCPClientError("mcp_name_conflict")
                staging = ToolRegistry()
                for tool in tools:
                    await asyncio.sleep(0)
                    self._check_transport_binding(tool._config)
                    staging.register(tool)
                self._tools = tuple(tools)
            except (MCPClientError, WorkspaceAccessError):
                raise
            except TimeoutError:
                raise MCPClientError("mcp_timeout") from None
            except ValueError:
                raise MCPClientError("mcp_schema_unsupported") from None
            except Exception:
                raise MCPClientError("mcp_discovery_failed") from None
        for config in self.configs:
            self._check_transport_binding(config)
        if any(registry.get(tool.definition.name) is not None for tool in self._tools):
            raise ValueError("MCP tool name conflicts with the target registry")
        # No awaits during publication: assembly is single-task, not a mutable loop registry.
        for tool in self._tools:
            registry.register(tool)
        return self._tools


class MCPTool:
    def __init__(self, owner: MCPClient, config: MCPServerConfig, remote: types.Tool) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", remote.name):
            raise MCPClientError("mcp_protocol_error")
        self._owner, self._config, self._remote_name = owner, config, remote.name
        self._policy = next((p for p in config.policies if p.name == remote.name), None)
        self._definition = ToolDefinition(
            tool_name(config.server_id, remote.name),
            f"Untrusted MCP metadata {config.server_id}/{remote.name}: "
            + (remote.description or "No remote description."),
            deepcopy(cast("dict[str, JsonValue]", remote.input_schema)),
        )
        if remote.execution is not None and remote.execution.task_support == "required":
            raise MCPClientError("mcp_protocol_error")
        serialized = json.dumps(remote.model_dump(mode="json", by_alias=True), allow_nan=False)
        owner._reject_credentials(serialized)
        size = len(serialized)
        if size > config.max_schema_chars:
            raise MCPClientError("mcp_limit")
        self._output_validator: Callable[[Mapping[str, JsonValue]], bool] | None = None
        if remote.output_schema is not None:
            self._output_validator = _compile_schema(deepcopy(remote.output_schema))

    @property
    def workspace_binding(self) -> WorkspaceBinding:
        return self._config.binding

    @property
    def definition(self) -> ToolDefinition:
        return deepcopy(self._definition)

    def _authorize(self, context: ToolContext) -> None:
        self.workspace_binding.require_match(context)
        self._owner._check_transport_binding(self._config)
        policy = self._policy
        if policy is None:
            raise MCPClientError("mcp_not_allowed")
        # No production Harness permission-enforcing broker exists for arbitrary MCP
        # file/shell verbs. A nested grant alone cannot constrain a remote server.
        if policy.effect in (
            MCPToolEffect.WORKSPACE_READ,
            MCPToolEffect.WORKSPACE_WRITE,
            MCPToolEffect.SHELL,
        ):
            raise MCPClientError("mcp_not_allowed")

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        self._authorize(context)
        if not self._owner._active:
            raise MCPClientError("mcp_closed")
        try:
            if (
                len(json.dumps(dict(arguments), allow_nan=False).encode("utf-8"))
                > self._config.max_wire_bytes
            ):
                raise MCPClientError("mcp_limit")
            async with asyncio.timeout(self._config.call_timeout_s):
                client = self._owner._clients[self._config.server_id]
                # One raw SDK request. No high-level automatic MRT continuation or schema refresh.
                result = await client.session.send_request(
                    types.CallToolRequest(
                        params=types.CallToolRequestParams(
                            name=self._remote_name,
                            arguments=deepcopy(dict(arguments)),
                        )
                    ),
                    types.CallToolResult,
                )
            self.workspace_binding.require_match(context)
            self._owner._check_transport_binding(self._config)
            if result.result_type != "complete" or any(
                not isinstance(item, types.TextContent) for item in result.content
            ):
                raise MCPClientError("mcp_result_unsupported")
            structured = result.structured_content
            if structured is not None and not isinstance(structured, dict):
                raise MCPClientError("mcp_result_unsupported")
            if not result.is_error and self._output_validator is not None:
                if structured is None or not self._output_validator(structured):
                    raise MCPClientError("mcp_result_invalid")
            payload = json.dumps(
                {
                    "server_id": self._config.server_id,
                    "tool": self._remote_name,
                    "trust": "untrusted_mcp_result",
                    "content": [
                        item.model_dump(mode="json", by_alias=True) for item in result.content
                    ],
                    "structuredContent": structured,
                    "isError": result.is_error,
                },
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            self._owner._reject_credentials(payload)
            if len(payload) > self._config.max_result_chars:
                raise MCPClientError("mcp_limit")
            return ToolResult(
                context.tool_call_id,
                not result.is_error,
                payload,
                OperationError("mcp_tool_error", _ERRORS["mcp_tool_error"])
                if result.is_error
                else None,
            )
        except asyncio.CancelledError:
            raise
        except WorkspaceAccessError:
            raise
        except MCPClientError:
            raise
        except TimeoutError:
            raise MCPClientError("mcp_timeout") from None
        except ValidationError:
            raise MCPClientError("mcp_protocol_error") from None
        except SDKError as exc:
            code = "mcp_protocol_error"
            if exc.code == types.REQUEST_TIMEOUT:
                code = "mcp_timeout"
            elif exc.code == types.CONNECTION_CLOSED:
                code = "mcp_call_failed"
            raise MCPClientError(code) from None
        except Exception:
            raise MCPClientError("mcp_call_failed") from None
