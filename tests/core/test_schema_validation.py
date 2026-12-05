"""Draft 2020-12 schemas, explicit formats and same-document-only references."""

import asyncio
import socket
import urllib.request
from collections.abc import Iterator
from typing import cast

import pytest

from assistant.core import AgentConfig, AgentRequest, JsonValue, ToolCall
from assistant.core.tools import ToolDispatcher, ToolRegistry
from tests.core.fakes import FakeTool

_DIALECT = "https://json-schema.org/draft/2020-12/schema"


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    attempts: list[str] = []

    def deny(*args: object, **kwargs: object) -> None:
        attempts.append("network/url retrieval")
        raise AssertionError("schema processing must not perform network or URL I/O")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(urllib.request, "urlopen", deny)
    yield
    assert attempts == []


def register(schema: dict[str, JsonValue]) -> tuple[ToolRegistry, FakeTool]:
    tool = FakeTool()
    tool.schema = schema
    registry = ToolRegistry()
    registry.register(tool)
    return registry, tool


def test_nested_objects_arrays_enum_constraints_and_composition() -> None:
    registry, _ = register(
        {
            "$schema": _DIALECT,
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "minLength": 2,
                            "maxLength": 8,
                            "pattern": "^[A-Z]",
                        },
                        "role": {"enum": ["reader", "owner"]},
                    },
                    "required": ["name", "role"],
                    "additionalProperties": False,
                },
                "values": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 3,
                    "uniqueItems": True,
                    "items": {"type": "integer", "minimum": 1, "exclusiveMaximum": 10},
                },
                "choice": {"oneOf": [{"type": "null"}, {"type": "string", "const": "auto"}]},
                "number": {
                    "allOf": [{"type": "number", "minimum": 0}, {"maximum": 10}],
                    "multipleOf": 2,
                },
                "id": {"anyOf": [{"type": "integer"}, {"type": "string", "minLength": 1}]},
            },
            "required": ["user", "values", "choice", "number", "id"],
            "additionalProperties": False,
        }
    )
    valid: dict[str, JsonValue] = {
        "user": {"name": "Alice", "role": "reader"},
        "values": [1, 2],
        "choice": "auto",
        "number": 4,
        "id": 12,
    }
    assert registry.validate_arguments("echo", valid)
    invalid_values: list[tuple[str, JsonValue]] = [
        ("user", {"name": "a", "role": "reader"}),
        ("user", {"name": "Alice", "role": "other"}),
        ("values", [0]),
        ("values", [1, 1]),
        ("values", [1, 2, 3, 4]),
        ("choice", "other"),
        ("number", 3),
        ("number", 12),
        ("id", []),
    ]
    for key, value in invalid_values:
        assert not registry.validate_arguments("echo", {**valid, key: value})


def test_conditionals_unevaluated_properties_and_boolean_subschemas() -> None:
    registry, _ = register(
        {
            "type": "object",
            "properties": {
                "kind": {"enum": ["short", "long"]},
                "text": {"type": "string"},
                "forbidden": False,
            },
            "required": ["kind", "text"],
            "if": {"properties": {"kind": {"const": "short"}}},
            "then": {"properties": {"text": {"maxLength": 3}}},
            "else": {"properties": {"text": {"minLength": 4}}},
            "unevaluatedProperties": False,
        }
    )
    assert registry.validate_arguments("echo", {"kind": "short", "text": "abc"})
    assert registry.validate_arguments("echo", {"kind": "long", "text": "abcd"})
    assert not registry.validate_arguments("echo", {"kind": "long", "text": "abc"})
    assert not registry.validate_arguments("echo", {"kind": "short", "text": "abc", "extra": 1})
    assert not registry.validate_arguments("echo", {"kind": "short", "text": "abc", "forbidden": 1})


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "bogus"},
        {"required": "text"},
        {"properties": {"text": 17}},
        {"allOf": []},
        {"items": []},
        {"type": "object", "minimum": "zero"},
        {"$defs": {"bad": {"type": "unknown"}}},
        {"$ref": 1},
    ],
)
def test_invalid_schemas_are_rejected_before_registration(schema: dict[str, JsonValue]) -> None:
    tool = FakeTool()
    tool.schema = schema
    registry = ToolRegistry()
    with pytest.raises(ValueError):
        registry.register(tool)
    assert registry.get("echo") is None


@pytest.mark.parametrize(
    "dialect", ["http://json-schema.org/draft-07/schema#", "https://invalid/draft"]
)
def test_other_dialects_are_not_silently_selected(dialect: str) -> None:
    with pytest.raises(ValueError):
        register({"$schema": dialect, "type": "object"})
    with pytest.raises(ValueError):
        register({"$defs": {"unused": {"$schema": dialect}}})


@pytest.mark.parametrize(
    "reference",
    [
        "https://example.invalid/schema",
        "http://example.invalid/schema#/text",
        "file:///tmp/schema.json",
        "other.json#/$defs/text",
        "/tmp/schema.json",
        "//example.invalid/schema",
        "urn:example:external",
    ],
)
@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
def test_external_references_are_rejected_even_in_unused_schema_branches(
    reference: str,
    keyword: str,
) -> None:
    with pytest.raises(ValueError):
        register({"$defs": {"unused": {keyword: reference}}, "type": "object"})


def test_local_pointer_and_anchor_references_and_detached_definitions() -> None:
    schema: dict[str, JsonValue] = {
        "$schema": _DIALECT,
        "$id": "https://example.invalid/identifier-only",
        "$defs": {
            "text": {"$anchor": "word", "type": "string", "minLength": 2},
            "a/b~c": {"type": "integer"},
        },
        "type": "object",
        "properties": {
            "first": {"$ref": "#/$defs/text"},
            "second": {"$ref": "#word"},
            "third": {"$ref": "#/$defs/a~1b~0c"},
        },
        "required": ["first", "second", "third"],
    }
    registry, tool = register(schema)
    tool.schema["$defs"] = {}
    definition = registry.definitions(("echo",))[0]
    cast("dict[str, JsonValue]", definition.input_schema)["$defs"] = {}
    assert registry.validate_arguments("echo", {"first": "ab", "second": "cd", "third": 2})
    assert not registry.validate_arguments("echo", {"first": "a", "second": "cd", "third": 2})


def test_embedded_resource_ids_do_not_cause_external_retrieval() -> None:
    registry, _ = register(
        {
            "$id": "https://example.invalid/root",
            "$defs": {
                "inner": {
                    "$id": "https://example.invalid/inner",
                    "$defs": {"text": {"type": "string"}},
                    "type": "object",
                    "properties": {"text": {"$ref": "#/$defs/text"}},
                    "required": ["text"],
                }
            },
            "$ref": "#/$defs/inner",
        }
    )
    assert registry.validate_arguments("echo", {"text": "hello"})
    assert not registry.validate_arguments("echo", {"text": 42})


def test_recursive_local_dynamic_reference() -> None:
    registry, _ = register(
        {
            "$dynamicAnchor": "node",
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "children": {"type": "array", "items": {"$dynamicRef": "#node"}},
            },
            "required": ["text"],
            "additionalProperties": False,
        }
    )
    assert registry.validate_arguments("echo", {"text": "root", "children": [{"text": "leaf"}]})
    assert not registry.validate_arguments("echo", {"text": "root", "children": [{"text": 1}]})


@pytest.mark.parametrize("reference", ["#/$defs/missing", "#missing-anchor"])
def test_unresolvable_local_reference_is_rejected_at_registration(reference: str) -> None:
    with pytest.raises(ValueError):
        register({"$defs": {"unused": {"$ref": reference}}})


def test_reference_target_is_checked_even_if_stored_in_annotation() -> None:
    with pytest.raises(ValueError):
        register({"$ref": "#/default", "default": {"$ref": "https://example.invalid/schema"}})
    with pytest.raises(ValueError):
        register({"$ref": "#/default", "default": {"format": "unknown-format"}})
    with pytest.raises(ValueError):
        register({"$ref": "#/default", "default": {"type": 123}})


def test_annotation_data_is_not_mistaken_for_a_schema() -> None:
    data: dict[str, JsonValue] = {"$ref": "https://example.invalid/data", "format": "unknown"}
    registry, _ = register({"properties": {"text": {"const": data}}, "default": data})
    assert registry.validate_arguments("echo", {"text": data})


@pytest.mark.parametrize(
    "format_name,valid,invalid",
    [
        ("date", "2026-02-28", "2026-02-30"),
        ("email", "user@example.invalid", "not-an-email"),
        ("ipv4", "192.0.2.1", "999.999.999.999"),
        ("ipv6", "2001:db8::1", "invalid-ipv6"),
        ("regex", "^a+$", "("),
        ("uuid", "123e4567-e89b-12d3-a456-426614174000", "not-a-uuid"),
    ],
)
def test_supported_formats_are_assertions(format_name: str, valid: str, invalid: str) -> None:
    registry, _ = register({"properties": {"text": {"type": "string", "format": format_name}}})
    assert registry.validate_arguments("echo", {"text": valid})
    assert not registry.validate_arguments("echo", {"text": invalid})


@pytest.mark.parametrize("format_name", ["date-time", "hostname", "custom-format"])
def test_unsupported_formats_are_rejected_even_in_unused_definitions(format_name: str) -> None:
    with pytest.raises(ValueError):
        register({"$defs": {"unused": {"format": format_name}}})


@pytest.mark.asyncio
async def test_nested_arguments_are_validated_before_tool_execution_without_raw_error_leaks() -> (
    None
):
    registry, tool = register(
        {
            "type": "object",
            "properties": {
                "text": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {"enum": ["allowed"]},
                            "minItems": 1,
                        }
                    },
                    "required": ["items"],
                    "additionalProperties": False,
                }
            },
            "required": ["text"],
        }
    )
    dispatcher = ToolDispatcher(registry, AgentConfig("model", allowed_tool_names=("echo",)))
    req = AgentRequest("task", "alice", "conversation", "hello")
    deadline = asyncio.get_running_loop().time() + 1
    bad = await dispatcher.dispatch(
        ToolCall("bad", "echo", '{"text":{"items":["sensitive invalid input"]}}'),
        req,
        deadline=deadline,
    )
    assert not bad.ok and bad.error is not None and bad.error.code == "invalid_arguments"
    assert "sensitive invalid input" not in repr(bad)
    assert tool.calls == []
    good = await dispatcher.dispatch(
        ToolCall("good", "echo", '{"text":{"items":["allowed"]}}'),
        req,
        deadline=deadline,
    )
    assert good.ok and len(tool.calls) == 1


def test_empty_enum_is_valid_but_accepts_no_arguments() -> None:
    registry, _ = register({"enum": []})
    assert not registry.validate_arguments("echo", {})


def test_invalid_schema_traceback_does_not_disclose_original_schema() -> None:
    import traceback

    marker = "SCHEMA_DIAGNOSTIC_CONTROL_SECRET"
    with pytest.raises(ValueError) as caught:
        register({"type": marker})
    assert marker not in str(caught.value)
    assert marker not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "pattern",
    [
        "^(a+)+$",
        "(a|aa)+$",
        "a+$",
        r"^(a)\1$",
        "(?=a)a",
        "^a+a+$",
        "^a{1,99999}$",
    ],
)
def test_unsafe_regex_is_rejected_at_registration(pattern: str) -> None:
    with pytest.raises(ValueError):
        register({"properties": {"text": {"pattern": pattern}}})
    with pytest.raises(ValueError):
        register({"patternProperties": {pattern: {"type": "string"}}})


@pytest.mark.parametrize(
    "case",
    [
        "size",
        "depth",
        "width",
        "enum",
        "composition",
        "cycle",
        "expansion",
        "unknown",
        "nested_dialect",
    ],
)
def test_schema_profile_admission_limits(case: str) -> None:
    schema: dict[str, JsonValue] = {"type": "object"}
    if case == "size":
        schema["description"] = "x" * 64001
    elif case == "depth":
        for _ in range(20):
            schema = {"properties": {"x": schema}}
    elif case == "width":
        schema["properties"] = {str(i): {} for i in range(257)}
    elif case == "enum":
        schema["enum"] = list(range(65))
    elif case == "composition":
        schema["allOf"] = [{} for _ in range(9)]
    elif case == "cycle":
        schema["$ref"] = "#"
    elif case == "expansion":
        definitions: dict[str, JsonValue] = {"leaf": {"type": "object"}}
        previous = "leaf"
        for index in range(4):
            name = f"level{index}"
            definitions[name] = {"allOf": [{"$ref": f"#/$defs/{previous}"} for _ in range(8)]}
            previous = name
        schema = {"$defs": definitions, "$ref": f"#/$defs/{previous}"}
    elif case == "unknown":
        schema["customAssertion"] = True
    else:
        schema["properties"] = {"x": {"$schema": _DIALECT}}
    with pytest.raises(ValueError):
        register(schema)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["raw_size", "depth", "nodes", "number", "work", "regex_format"])
async def test_resource_rejection_never_executes_tool_or_starves_loop(case: str) -> None:
    import json

    from assistant.core.tools.schema_policy import MAX_ARGUMENT_CHARS

    schema: dict[str, JsonValue] = {"type": "object"}
    if case == "work":
        schema["properties"] = {"values": {"uniqueItems": True}}
    elif case == "regex_format":
        schema["properties"] = {"text": {"format": "regex"}}
    registry, tool = register(schema)
    raw = {
        "raw_size": " " * (MAX_ARGUMENT_CHARS + 1),
        "depth": '{"x":' + "[" * 33 + "0" + "]" * 33 + "}",
        "nodes": json.dumps({"x": [[0] * 256 for _ in range(17)]}),
        "number": '{"x":' + "1" * 129 + "}",
        "work": json.dumps({"values": list(range(256))}),
        "regex_format": json.dumps({"text": "^(a+)+$"}),
    }[case]
    dispatcher = ToolDispatcher(registry, AgentConfig("model", allowed_tool_names=("echo",)))
    tick = asyncio.Event()
    asyncio.get_running_loop().call_soon(tick.set)
    result = await dispatcher.dispatch(
        ToolCall("call", "echo", raw),
        AgentRequest("task", "alice", "conversation", "hello"),
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert tick.is_set()  # Dispatcher cooperates even on immediate admission failures.
    assert result.error and result.error.code == "invalid_arguments"
    assert not tool.calls


def test_profile_keeps_flat_regex_and_array_composition_semantics() -> None:
    registry, _ = register(
        {
            "properties": {
                "revision": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,256}$"},
                "items": {
                    "type": "array",
                    "contains": {"type": "integer"},
                    "minContains": 1,
                    "maxContains": 2,
                },
            }
        }
    )
    assert registry.validate_arguments("echo", {"revision": "r_01", "items": [1, "x"]})
    assert not registry.validate_arguments("echo", {"revision": "bad/path", "items": [1]})
    assert not registry.validate_arguments("echo", {"revision": "r0", "items": [1, 2, 3]})


@pytest.mark.asyncio
async def test_expired_operation_budget_after_validation_never_starts_tool() -> None:
    registry, tool = register({"type": "object"})
    dispatcher = ToolDispatcher(
        registry, AgentConfig("model", allowed_tool_names=("echo",), tool_timeout_s=1e-9)
    )
    result = await dispatcher.dispatch(
        ToolCall("call", "echo", "{}"),
        AgentRequest("task", "alice", "conversation", "hello"),
        deadline=asyncio.get_running_loop().time() + 1,
    )
    assert result.error and result.error.code == "tool_timeout"
    assert not tool.calls


@pytest.mark.asyncio
async def test_validation_batch_keeps_event_loop_responsive() -> None:
    import json

    registry, tool = register({"properties": {"text": {"pattern": "^a+$"}}})
    dispatcher = ToolDispatcher(registry, AgentConfig("model", allowed_tool_names=("echo",)))
    ticks = 0
    running = True

    async def heartbeat() -> None:
        nonlocal ticks
        while running:
            ticks += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(heartbeat())
    try:
        raw = json.dumps({"text": "a" * 10000 + "!"})
        for index in range(10):
            result = await dispatcher.dispatch(
                ToolCall(str(index), "echo", raw),
                AgentRequest("task", "alice", "conversation", "hello"),
                deadline=asyncio.get_running_loop().time() + 1,
            )
            assert result.error and result.error.code == "invalid_arguments"
        assert ticks >= 10
        assert not tool.calls
    finally:
        running = False
        await task


def test_unsafe_schema_rejected_before_library_metavalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Unsafe regex reached jsonschema metavalidation")

    monkeypatch.setattr(
        "assistant.core.tools.registry.Draft202012Validator.check_schema", forbidden
    )
    with pytest.raises(ValueError):
        register({"properties": {"text": {"pattern": "^(a+)+$"}}})
