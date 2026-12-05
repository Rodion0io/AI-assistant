"""Trusted per-run MCP configuration; no model-provided connections or grants."""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from urllib.parse import urlsplit

from ..contracts import ShellPermission, WorkspaceBinding, WorkspaceWritePermission


class MCPToolEffect(StrEnum):
    READ_ONLY = "read_only"
    EXTERNAL = "external"
    WORKSPACE_READ = "workspace_read"
    WORKSPACE_WRITE = "workspace_write"
    SHELL = "shell"


@dataclass(frozen=True, slots=True)
class MCPToolPolicy:
    """Trusted classification, never inferred from server annotations.

    This is also the explicit external-action grant. Harness must enforce each
    policy on the server side; a local policy cannot constrain an arbitrary remote
    server. Unclassified tools remain unexecutable even if allowlisted.
    """

    name: str
    effect: MCPToolEffect
    write_permission: WorkspaceWritePermission | None = None
    shell_permission: ShellPermission | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", self.name):
            raise ValueError("Invalid remote tool name")
        if not isinstance(self.effect, MCPToolEffect):
            raise ValueError("Tool effect must be a trusted MCPToolEffect")
        if self.effect == MCPToolEffect.WORKSPACE_WRITE and self.write_permission is None:
            raise ValueError("Workspace mutation requires WorkspaceWritePermission")
        if self.effect == MCPToolEffect.SHELL and self.shell_permission is None:
            raise ValueError("Shell tools require ShellPermission")


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    server_id: str
    binding: WorkspaceBinding
    endpoint: str | None = None  # None requires an injected isolated Harness transport.
    bearer_token: str | None = field(default=None, repr=False)
    policies: tuple[MCPToolPolicy, ...] = ()
    connect_timeout_s: float = 10
    discovery_timeout_s: float = 10
    call_timeout_s: float = 30
    close_timeout_s: float = 5
    max_tools: int = 128
    max_pages: int = 16
    max_schema_chars: int = 64_000
    max_result_chars: int = 64_000
    max_wire_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,15}", self.server_id):
            raise ValueError("server_id must be a short lowercase ASCII identifier")
        if not isinstance(self.binding, WorkspaceBinding):
            raise ValueError("MCP connections require a per-run WorkspaceBinding")
        if self.endpoint is not None:
            parts = urlsplit(self.endpoint)
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.username
                or parts.password
                or parts.query
                or parts.fragment
                or any(ord(char) < 33 or ord(char) == 127 for char in self.endpoint)
                or (self.bearer_token and self.bearer_token in self.endpoint)
            ):
                raise ValueError(
                    "Expected a trusted HTTP endpoint without credentials/query/fragment"
                )
        if self.bearer_token is not None and (
            not isinstance(self.bearer_token, str)
            or re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", self.bearer_token) is None
        ):
            raise ValueError("Invalid bearer token")
        if self.endpoint is None and self.bearer_token is not None:
            raise ValueError("Bearer tokens belong only to configured HTTP connections")
        if not isinstance(self.policies, tuple) or any(
            not isinstance(p, MCPToolPolicy) for p in self.policies
        ):
            raise ValueError("Policies must be an immutable tuple")
        if len({policy.name for policy in self.policies}) != len(self.policies):
            raise ValueError("Duplicate trusted tool policy")
        for policy in self.policies:
            for grant in (policy.write_permission, policy.shell_permission):
                if grant is not None and grant.binding != self.binding:
                    raise ValueError("MCP permission belongs to a different run")
        for value in (
            self.connect_timeout_s,
            self.discovery_timeout_s,
            self.call_timeout_s,
            self.close_timeout_s,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError("MCP timeouts must be finite and positive")
        for value in (
            self.max_tools,
            self.max_pages,
            self.max_schema_chars,
            self.max_result_chars,
            self.max_wire_bytes,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("MCP limits must be positive integers")
