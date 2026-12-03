"""Static registry with detached definitions and an explicit flat-schema subset.

This is NOT a general JSON Schema validator. Until jsonschema is approved, only
flat objects with scalar property types, required and boolean additionalProperties
are accepted. Unsupported keywords are rejected, never silently ignored.
"""

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from ..contracts import (
    AgentRequest,
    JsonValue,
    OperationError,
    Tool,
    ToolDefinition,
    WorkspaceAccessError,
    WorkspaceBinding,
)

_SCALAR_TYPES = {"string", "integer", "number", "boolean", "null"}
_ROOT_KEYS = {"type", "properties", "required", "additionalProperties", "description"}


def _check_flat_schema(schema: Mapping[str, JsonValue]) -> None:
    if set(schema) - _ROOT_KEYS or schema.get("type") != "object":
        raise ValueError("only the documented flat object schema subset is supported")
    if "description" in schema and not isinstance(schema["description"], str):
        raise ValueError("schema description must be a string")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("properties must be an object")
    for name, spec in properties.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise ValueError("property schemas must be objects")
        if set(spec) - {"type", "description"}:
            raise ValueError("unsupported property schema keyword")
        kind = spec.get("type")
        if not isinstance(kind, str) or kind not in _SCALAR_TYPES:
            raise ValueError("property type must be a supported scalar type")
        if "description" in spec and not isinstance(spec["description"], str):
            raise ValueError("property description must be a string")
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise ValueError("required must be an array of names")
    if len(set(required)) != len(required):
        raise ValueError("required names must be unique")
    if not isinstance(schema.get("additionalProperties", True), bool):
        raise ValueError("additionalProperties must be boolean")


def _matches_scalar(value: JsonValue, kind: JsonValue) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if isinstance(value, int):
            return True
        return isfinite(value) and (kind == "number" or value.is_integer())
    return False


@dataclass(frozen=True, slots=True)
class _Entry:
    tool: Tool
    definition: ToolDefinition
    binding: WorkspaceBinding | None


class ToolRegistry:
    """Register during assembly, permanently freeze before the first run.

    Registration trusts the implementation, not tool output. Assembly must only
    supply approved tools without external changes until permissions exist.
    """

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._frozen = False

    def register(self, tool: Tool) -> None:
        if self._frozen:
            raise RuntimeError("tool registry is frozen")
        definition = tool.definition
        if not isinstance(definition, ToolDefinition):
            raise ValueError("tool must provide a ToolDefinition")
        if not isinstance(definition.name, str) or not isinstance(definition.description, str):
            raise ValueError("tool name and description must be strings")
        if not isinstance(definition.input_schema, Mapping):
            raise ValueError("input_schema must be an object")
        snapshot = ToolDefinition(
            definition.name, definition.description, deepcopy(dict(definition.input_schema))
        )
        if snapshot.name in self._entries:
            raise ValueError("tool name is already registered")
        # Reject non-JSON data and non-finite numbers, without executing schema code.
        try:
            json.dumps(snapshot.input_schema, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("tool schema must be finite JSON data") from exc
        _check_flat_schema(snapshot.input_schema)
        binding = tool.workspace_binding
        if binding is not None and not isinstance(binding, WorkspaceBinding):
            raise ValueError("workspace binding must be a WorkspaceBinding or None")
        self._entries[snapshot.name] = _Entry(tool, snapshot, binding)

    def freeze(self) -> None:
        self._frozen = True

    def get(self, name: str) -> Tool | None:
        """Lookup does not itself grant execution permission."""
        entry = self._entries.get(name)
        return entry.tool if entry is not None else None

    def definitions(self, allowed_tool_names: Sequence[str]) -> tuple[ToolDefinition, ...]:
        allowed = set(allowed_tool_names)
        return tuple(
            deepcopy(entry.definition) for name, entry in self._entries.items() if name in allowed
        )

    def validate_scope(self, request: AgentRequest, name: str | None = None) -> None:
        entries = self._entries.values() if name is None else (self._entries[name],)
        for entry in entries:
            if entry.tool.workspace_binding != entry.binding:
                raise WorkspaceAccessError(
                    OperationError(
                        "workspace_scope_mismatch",
                        "Tool workspace binding changed after registration.",
                    )
                )
            if entry.binding is not None:
                entry.binding.require_match(request)

    def validate_arguments(self, name: str, arguments: Mapping[str, JsonValue]) -> bool:
        """Validate exactly the flat schema subset checked at registration."""
        schema = self._entries[name].definition.input_schema
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        assert isinstance(properties, dict) and isinstance(required, list)
        if any(name not in arguments for name in required if isinstance(name, str)):
            return False
        if schema.get("additionalProperties", True) is False and set(arguments) - set(properties):
            return False
        for name, value in arguments.items():
            if name in properties:
                spec = properties[name]
                assert isinstance(spec, dict)
                if not _matches_scalar(value, spec["type"]):
                    return False
        return True
