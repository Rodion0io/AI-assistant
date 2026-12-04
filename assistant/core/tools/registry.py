"""Static registry with offline Draft 2020-12 validation and detached definitions."""

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass

# jsonschema does not ship typing metadata; keep the untyped boundary at this import.
from jsonschema import Draft202012Validator, FormatChecker, SchemaError, ValidationError  # type: ignore[import-untyped]
from referencing import Registry
from referencing.exceptions import CannotDetermineSpecification, Unresolvable
from referencing.jsonschema import DRAFT202012, Schema

from ..contracts import (
    AgentRequest,
    JsonValue,
    OperationError,
    Tool,
    ToolDefinition,
    WorkspaceAccessError,
    WorkspaceBinding,
)

_DIALECT = "https://json-schema.org/draft/2020-12/schema"
# Keep support deterministic: optional packages installed elsewhere must not
# silently turn previously unchecked formats into assertions (or vice versa).
_FORMATS = ("date", "email", "ipv4", "ipv6", "regex", "uuid")


def _compile_schema(schema: Mapping[str, JsonValue]) -> Callable[[Mapping[str, JsonValue]], bool]:
    """Use library validation; traversal only enforces dialect/ref/format policy.

    Walk actual subschemas rather than arbitrary data in const/default/examples.
    Also inspect referenced targets: a JSON pointer may turn annotation data
    into an evaluated schema. The resource registry never retrieves documents.
    """
    try:
        Draft202012Validator.check_schema(schema)
        root = DRAFT202012.create_resource(schema)
        # An explicit empty Registry has no retrieval callback. Unlike the
        # jsonschema default registry, it cannot fetch missing resources.
        offline = Registry[Schema]().with_resource(root.id() or "", root)
        pending = [(root, offline.resolver_with_root(root))]
        visited: set[int] = set()
        while pending:
            resource, resolver = pending.pop()
            node = resource.contents
            if isinstance(node, bool) or id(node) in visited:
                continue
            visited.add(id(node))
            if "$schema" in node and node["$schema"] not in (_DIALECT, _DIALECT + "#"):
                raise ValueError("only Draft 2020-12 is supported")
            if "format" in node and node["format"] not in _FORMATS:
                raise ValueError("format is not supported as an assertion")
            for keyword in ("$ref", "$dynamicRef"):
                if keyword not in node:
                    continue
                reference = node[keyword]
                if not isinstance(reference, str) or (reference and not reference.startswith("#")):
                    raise ValueError("only same-document references are allowed")
                resolved = resolver.lookup(reference)
                Draft202012Validator.check_schema(resolved.contents)
                pending.append((DRAFT202012.create_resource(resolved.contents), resolved.resolver))
            for child_schema in DRAFT202012.subresources_of(node):
                child = DRAFT202012.create_resource(child_schema)
                pending.append((child, resolver.in_subresource(child)))
        validator = Draft202012Validator(
            schema,
            registry=offline,
            format_checker=FormatChecker(formats=_FORMATS),
        )
    except (
        SchemaError,
        Unresolvable,
        CannotDetermineSpecification,
        ValueError,
        TypeError,
        RecursionError,
    ) as exc:
        raise ValueError("Tool schema is invalid or violates dialect/ref/format policy.") from exc

    def validate(arguments: Mapping[str, JsonValue]) -> bool:
        try:
            validator.validate(arguments)
        except (ValidationError, Unresolvable, RecursionError):
            return False
        return True

    return validate


@dataclass(frozen=True, slots=True)
class _Entry:
    tool: Tool
    definition: ToolDefinition
    binding: WorkspaceBinding | None
    validate: Callable[[Mapping[str, JsonValue]], bool]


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
        validate = _compile_schema(snapshot.input_schema)
        binding = tool.workspace_binding
        if binding is not None and not isinstance(binding, WorkspaceBinding):
            raise ValueError("workspace binding must be a WorkspaceBinding or None")
        self._entries[snapshot.name] = _Entry(tool, snapshot, binding, validate)

    @property
    def is_frozen(self) -> bool:
        return self._frozen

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
        """Validate against the registered, detached Draft 2020-12 schema."""
        return self._entries[name].validate(arguments)
