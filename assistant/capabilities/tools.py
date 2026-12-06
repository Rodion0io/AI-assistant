"""Small adapters from capability functions to the Core Tool protocol."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import cast

from assistant.core import (
    JsonValue,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolResult,
    WorkspaceBinding,
)


class CapabilityError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


Arguments = Mapping[str, JsonValue]
Handler = Callable[[Arguments, ToolContext], Awaitable[dict[str, JsonValue]]]


class CapabilityTool:
    def __init__(
        self,
        name: str,
        description: str,
        properties: Mapping[str, JsonValue],
        required: list[str],
        handler: Handler,
        *,
        binding: WorkspaceBinding | None = None,
    ) -> None:
        self._definition = ToolDefinition(
            name,
            description,
            {
                "type": "object",
                "properties": dict(properties),
                "required": list(required),
                "additionalProperties": False,
            },
        )
        self._handler = handler
        self._binding = binding

    @property
    def workspace_binding(self) -> WorkspaceBinding | None:
        return self._binding

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def execute(self, arguments: Arguments, context: ToolContext) -> ToolResult:
        if self._binding is not None:
            self._binding.require_match(context)
        try:
            result = await self._handler(arguments, context)
        except CapabilityError as exc:
            return ToolResult(
                context.tool_call_id,
                False,
                error=OperationError(exc.code, str(exc)),
            )
        return ToolResult(context.tool_call_id, True, json.dumps(result, ensure_ascii=False))


def text_property(limit: int) -> dict[str, JsonValue]:
    return {"type": "string", "minLength": 1, "maxLength": limit}


def integer_property(minimum: int, maximum: int) -> dict[str, JsonValue]:
    return {"type": "integer", "minimum": minimum, "maximum": maximum}


def argument_text(arguments: Arguments, key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CapabilityError("invalid_arguments", f"Expected nonempty {key}.")
    return value.strip()


def argument_int(arguments: Arguments, key: str, default: int) -> int:
    return cast(int, arguments.get(key, default))


def timestamp(value: str) -> datetime:
    try:
        instant = datetime.fromisoformat(value)
        if instant.utcoffset() is None or "T" not in value:
            raise ValueError
        return instant
    except (ValueError, OverflowError):
        raise CapabilityError(
            "invalid_datetime",
            "Use an ISO timestamp with an explicit UTC offset.",
        ) from None
