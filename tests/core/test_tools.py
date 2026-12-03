"""Registry and dispatcher tests for the documented flat-schema subset."""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from typing import cast

import pytest

from assistant.core import (
    AgentConfig,
    AgentRequest,
    JsonValue,
    OperationError,
    ToolCall,
    ToolContext,
    ToolExecutionError,
    ToolResult,
    WorkspaceAccessError,
    WorkspaceBinding,
)
from assistant.core.tools import ToolDispatcher, ToolRegistry
from tests.core.fakes import FakeTool


def setup_dispatcher(
    *,
    config: AgentConfig | None = None,
) -> tuple[ToolRegistry, ToolDispatcher, FakeTool]:
    tool = FakeTool()
    registry = ToolRegistry()
    registry.register(tool)
    dispatcher = ToolDispatcher(
        registry, config or AgentConfig("model", allowed_tool_names=("echo",))
    )
    return registry, dispatcher, tool


async def dispatch(dispatcher: ToolDispatcher, arguments: str, name: str = "echo") -> ToolResult:
    return await dispatcher.dispatch(
        ToolCall("call", name, arguments),
        AgentRequest("task", "alice", "conversation", "hello"),
        deadline=asyncio.get_running_loop().time() + 1,
    )


def test_registration_lookup_allowlist_and_freeze() -> None:
    registry = ToolRegistry()
    tool = FakeTool()
    registry.register(tool)
    assert registry.get("echo") is tool
    assert registry.get("missing") is None
    assert registry.definitions(()) == ()
    assert [definition.name for definition in registry.definitions(("echo",))] == ["echo"]
    with pytest.raises(ValueError):
        registry.register(FakeTool())
    registry.freeze()
    with pytest.raises(RuntimeError):
        registry.register(FakeTool("other"))


def test_schemas_are_detached_from_tool_and_every_returned_definition() -> None:
    tool = FakeTool()
    expected = deepcopy(tool.schema)
    registry = ToolRegistry()
    registry.register(tool)
    tool.schema["required"] = []
    first = registry.definitions(("echo",))[0]
    cast("dict[str, JsonValue]", first.input_schema)["properties"] = {}
    assert registry.definitions(("echo",))[0].input_schema == expected
    assert not registry.validate_arguments("echo", {})
    assert registry.validate_arguments("echo", {"text": "hello"})


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("$ref", "https://example.invalid/schema"),
        ("anyOf", []),
        ("enum", []),
        ("$schema", "https://json-schema.org/draft/2020-12/schema"),
        ("additionalProperties", {}),
        ("required", [1]),
    ],
)
def test_unsupported_or_malformed_root_schemas_fail_closed(keyword: str, value: JsonValue) -> None:
    tool = FakeTool()
    tool.schema[keyword] = value
    with pytest.raises(ValueError):
        ToolRegistry().register(tool)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "array"},
        {"type": "object"},
        {"type": ["string", "null"]},
        {"type": "string", "pattern": "abc"},
        {"type": "integer", "minimum": 0},
    ],
)
def test_nested_union_and_constraint_schemas_are_not_silently_accepted(
    schema: dict[str, JsonValue],
) -> None:
    tool = FakeTool()
    tool.schema["properties"] = {"text": schema}
    with pytest.raises(ValueError):
        ToolRegistry().register(tool)


@pytest.mark.asyncio
async def test_valid_dispatch_preserves_identity() -> None:
    registry, dispatcher, tool = setup_dispatcher()
    result = await dispatch(dispatcher, '{"text":"hello"}')
    assert result == ToolResult("call", True, "hello")
    assert tool.calls == [({"text": "hello"}, ToolContext("task", "alice", "conversation", "call"))]
    with pytest.raises(RuntimeError):
        registry.register(FakeTool("other"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        "{",
        "[]",
        "null",
        '{"text":"a","text":"b"}',
        '{"text":NaN}',
        '{"text":Infinity}',
        '{"text":1e999}',
        "{}",
        '{"text":1}',
        '{"text":"ok","extra":true}',
    ],
)
async def test_invalid_json_and_schema_arguments_do_not_execute_tool(arguments: str) -> None:
    _, dispatcher, tool = setup_dispatcher()
    result = await dispatch(dispatcher, arguments)
    assert not result.ok and result.error is not None
    assert result.error.code == "invalid_arguments"
    assert tool.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,allowed,code",
    [
        ("missing", (), "unknown_tool"),
        ("echo", (), "tool_not_allowed"),
    ],
)
async def test_unknown_and_forbidden_tools(name: str, allowed: tuple[str, ...], code: str) -> None:
    _, dispatcher, tool = setup_dispatcher(config=AgentConfig("model", allowed_tool_names=allowed))
    result = await dispatch(dispatcher, '{"text":"hello"}', name)
    assert result.error is not None and result.error.code == code
    assert tool.calls == []


@pytest.mark.parametrize(
    "kind,value,valid",
    [
        ("integer", 2, True),
        ("integer", 2.0, True),
        ("integer", 2.5, False),
        ("integer", True, False),
        ("number", False, False),
        ("number", 2.5, True),
        ("string", "text", True),
        ("string", None, False),
        ("boolean", True, True),
        ("boolean", 1, False),
        ("null", None, True),
        ("null", "null", False),
    ],
)
def test_scalar_subset_has_explicit_json_types(kind: str, value: JsonValue, valid: bool) -> None:
    tool = FakeTool()
    tool.schema["properties"] = {"text": {"type": kind}}
    registry = ToolRegistry()
    registry.register(tool)
    assert registry.validate_arguments("echo", {"text": value}) is valid


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", [True, False])
async def test_tool_errors_are_structured_and_sanitized(expected: bool) -> None:
    _, dispatcher, tool = setup_dispatcher()

    async def fail(arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        if expected:
            raise ToolExecutionError(OperationError("test_error", "Safe test error."))
        raise RuntimeError("sensitive raw tool details")

    tool.handler = fail
    result = await dispatch(dispatcher, '{"text":"hello"}')
    assert result.error is not None
    assert result.error.code == ("test_error" if expected else "tool_failed")
    assert "sensitive raw tool details" not in repr(result)
    assert len(tool.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["id", "type", "status", "content", "error"])
async def test_invalid_results_are_replaced_with_correctly_identified_errors(case: str) -> None:
    _, dispatcher, tool = setup_dispatcher()

    async def invalid(arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        result = ToolResult("wrong" if case == "id" else context.tool_call_id, True, "ok")
        if case == "type":
            return cast("ToolResult", object())
        if case == "status":
            object.__setattr__(result, "ok", "yes")
        if case == "content":
            object.__setattr__(result, "content", {})
        if case == "error":
            object.__setattr__(result, "error", "broken")
        return result

    tool.handler = invalid
    result = await dispatch(dispatcher, '{"text":"hello"}')
    assert result.tool_call_id == "call" and not result.ok
    assert result.error is not None and result.error.code == "tool_protocol_error"


@pytest.mark.asyncio
async def test_tool_timeout_is_not_retried_and_operation_is_cancelled() -> None:
    _, dispatcher, tool = setup_dispatcher(
        config=AgentConfig(
            "model",
            allowed_tool_names=("echo",),
            tool_timeout_s=0.01,
        )
    )
    stopped = asyncio.Event()

    async def block(arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        raise AssertionError("unreachable")

    tool.handler = block
    result = await dispatch(dispatcher, '{"text":"hello"}')
    assert result.error is not None and result.error.code == "tool_timeout"
    assert len(tool.calls) == 1 and stopped.is_set()


@pytest.mark.asyncio
async def test_expired_deadline_does_not_start_a_tool() -> None:
    _, dispatcher, tool = setup_dispatcher()
    with pytest.raises(TimeoutError):
        await dispatcher.dispatch(
            ToolCall("call", "echo", '{"text":"hi"}'),
            AgentRequest("task", "alice", "conversation", "hello"),
            deadline=0,
        )
    assert tool.calls == []


@pytest.mark.asyncio
async def test_output_is_bounded() -> None:
    _, dispatcher, _ = setup_dispatcher(
        config=AgentConfig(
            "model",
            allowed_tool_names=("echo",),
            max_tool_output_chars=3,
        )
    )
    result = await dispatch(dispatcher, '{"text":"long output"}')
    assert result.error is not None and result.error.code == "tool_output_limit"
    assert result.content is None


@pytest.mark.asyncio
async def test_bound_tools_reject_wrong_users_and_rebinding_before_io() -> None:
    registry, dispatcher, tool = setup_dispatcher()
    # Changing a formerly workspace-free implementation is also forbidden.
    tool.binding = WorkspaceBinding("task", "alice", "conversation")
    with pytest.raises(WorkspaceAccessError):
        await dispatch(dispatcher, '{"text":"hello"}')
    assert tool.calls == []
    tool = FakeTool(binding=WorkspaceBinding("task", "bob", "conversation"))
    registry = ToolRegistry()
    registry.register(tool)
    dispatcher = ToolDispatcher(registry, AgentConfig("model", allowed_tool_names=("echo",)))
    with pytest.raises(WorkspaceAccessError):
        await dispatch(dispatcher, '{"text":"hello"}')
    assert tool.calls == []


@pytest.mark.asyncio
async def test_suppressed_timeout_cannot_be_reported_as_success() -> None:
    _, dispatcher, tool = setup_dispatcher(
        config=AgentConfig(
            "model",
            allowed_tool_names=("echo",),
            tool_timeout_s=0.01,
        )
    )

    async def suppress(arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return ToolResult(context.tool_call_id, True, "late response")
        raise AssertionError("unreachable")

    tool.handler = suppress
    result = await dispatch(dispatcher, '{"text":"hello"}')
    assert result.error is not None and result.error.code == "tool_timeout"
    assert len(tool.calls) == 1
