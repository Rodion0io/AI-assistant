"""Static registry with offline Draft 2020-12 validation and detached definitions."""

import json
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

# jsonschema does not ship typing metadata; keep the untyped boundary at this import.
from jsonschema import Draft202012Validator, FormatChecker, SchemaError, ValidationError, validators  # type: ignore[import-untyped]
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
from .schema_policy import (
    MAX_SCHEMA_CHARS,
    MAX_SCHEMA_EXPANSION,
    MAX_VALIDATION_WORK,
    ValidationLimit,
    json_weights,
    safe_pattern,
)

_WORK: ContextVar[tuple[dict[int, int], list[int]] | None] = ContextVar("schema_work", default=None)


def _bounded_keyword(keyword: str, original: Any) -> Any:
    def evaluate(validator: Any, value: Any, instance: Any, schema: Any) -> Any:
        state = _WORK.get()
        if state is not None:
            weights, remaining = state
            cost = weights.get(id(instance), 1)
            if keyword == "uniqueItems" and value and isinstance(instance, list):
                cost *= len(instance) ** 2
            elif keyword == "enum":
                cost *= len(value)
            elif keyword == "pattern":
                cost *= len(value) + 1
            elif keyword == "patternProperties":
                cost *= 1 + sum(len(pattern) for pattern in value)
            elif keyword == "format" and value == "regex" and isinstance(instance, str):
                safe_pattern(instance)
            remaining[0] -= max(1, cost)
            if remaining[0] < 0:
                raise ValidationLimit("Schema validation exceeds its work budget")
        yield from original(validator, value, instance, schema)

    return evaluate


_BoundedValidator = validators.extend(
    Draft202012Validator,
    {key: _bounded_keyword(key, value) for key, value in Draft202012Validator.VALIDATORS.items()},
)
_ANNOTATIONS = {
    "$schema",
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$defs",
    "definitions",
    "$comment",
    "title",
    "description",
    "default",
    "examples",
    "readOnly",
    "writeOnly",
    "deprecated",
    "then",
    "else",
    "minContains",
    "maxContains",
}

_DIALECT = "https://json-schema.org/draft/2020-12/schema"
# Keep support deterministic: optional packages installed elsewhere must not
# silently turn previously unchecked formats into assertions (or vice versa).
_FORMATS = ("date", "email", "ipv4", "ipv6", "regex", "uuid")


def _compile_schema(schema: Mapping[str, JsonValue]) -> Callable[[Mapping[str, JsonValue]], bool]:
    """Use library validation with explicit admission and work-budget policies.

    Walk actual subschemas rather than arbitrary data in const/default/examples.
    Also inspect referenced targets: a JSON pointer may turn annotation data
    into an evaluated schema. The resource registry never retrieves documents.
    """
    try:
        json_weights(schema, schema=True)
        if len(json.dumps(schema, ensure_ascii=False, allow_nan=False)) > MAX_SCHEMA_CHARS:
            raise ValidationLimit("Schema exceeds its serialized size limit")
        root = DRAFT202012.create_resource(schema)
        # An explicit empty Registry has no retrieval callback. Unlike the
        # jsonschema default registry, it cannot fetch missing resources.
        offline = Registry[Schema]().with_resource(root.id() or "", root)
        pending: list[tuple[Any, Any, tuple[tuple[int, int], ...], int]] = [
            (root, offline.resolver_with_root(root), (), 0)
        ]
        expanded = 0
        referenced: dict[int, Any] = {}
        while pending:
            resource, resolver, ancestors, progress = pending.pop()
            node = resource.contents
            if isinstance(node, bool):
                continue
            if not isinstance(node, Mapping):
                raise ValueError("Subschemas must be objects or booleans")
            if ancestors and "$schema" in node:
                raise ValidationLimit("Nested/referenced dialect declarations are unsupported")
            previous = next((depth for identity, depth in ancestors if identity == id(node)), None)
            if previous is not None:
                if progress <= previous:
                    raise ValidationLimit("Non-descending schema recursion is unsupported")
                continue
            expanded += 1
            if expanded > MAX_SCHEMA_EXPANSION or len(ancestors) > 32:
                raise ValidationLimit("Schema reference expansion exceeds its limit")
            path = (*ancestors, (id(node), progress))
            if set(node) - (set(Draft202012Validator.VALIDATORS) | _ANNOTATIONS):
                raise ValidationLimit("Schema keyword is outside the supported profile")
            for keyword in ("allOf", "anyOf", "oneOf"):
                if keyword in node and len(node[keyword]) > 8:
                    raise ValidationLimit("Schema composition exceeds its limit")
            if "enum" in node and len(node["enum"]) > 64:
                raise ValidationLimit("Schema enum exceeds its limit")
            if "pattern" in node:
                safe_pattern(node["pattern"])
            for pattern in node.get("patternProperties", {}):
                safe_pattern(pattern)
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
                referenced[id(resolved.contents)] = resolved.contents
                pending.append(
                    (
                        DRAFT202012.create_resource(resolved.contents),
                        resolved.resolver,
                        path,
                        progress,
                    )
                )
            for child_schema in DRAFT202012.subresources_of(node):
                child = DRAFT202012.create_resource(child_schema)
                descending = (
                    any(
                        id(child_schema) == id(value)
                        for key in ("properties", "patternProperties")
                        for value in node.get(key, {}).values()
                    )
                    or any(
                        id(child_schema) == id(node.get(key))
                        for key in (
                            "items",
                            "contains",
                            "additionalProperties",
                            "unevaluatedProperties",
                            "unevaluatedItems",
                            "propertyNames",
                        )
                    )
                    or any(id(child_schema) == id(value) for value in node.get("prefixItems", []))
                )
                pending.append((child, resolver.in_subresource(child), path, progress + descending))
        Draft202012Validator.check_schema(schema)
        for target in referenced.values():
            Draft202012Validator.check_schema(target)
        validator = _BoundedValidator(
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
        AttributeError,
    ):
        # SchemaError diagnostics embed the schema, including potentially sensitive defaults.
        raise ValueError(
            "Tool schema is invalid or violates the supported validation profile."
        ) from None

    def validate(arguments: Mapping[str, JsonValue]) -> bool:
        token = None
        try:
            weights = json_weights(arguments)
            token = _WORK.set((weights, [MAX_VALIDATION_WORK]))
            validator.validate(arguments)
        except (ValidationError, Unresolvable, RecursionError, ValidationLimit, OverflowError):
            return False
        finally:
            if token is not None:
                _WORK.reset(token)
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
        json_weights(definition.input_schema, schema=True)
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
