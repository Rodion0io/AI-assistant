"""Sequential-call dispatcher: permission, JSON, scope, timeout and normalization."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import replace
from typing import cast

from ..contracts import (
    AgentConfig,
    AgentRequest,
    JsonValue,
    OperationError,
    Tool,
    ToolCall,
    ToolContext,
    ToolExecutionError,
    ToolResult,
    WorkspaceAccessError,
)
from ..instructions.agents import InstructionError
from .registry import ToolRegistry
from .schema_policy import check_json_text, parse_integer, parse_number


def check_active(deadline: float) -> None:
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON object key")
        result[name] = value
    return result


def failure(call_id: str, code: str, message: str) -> ToolResult:
    return ToolResult(call_id, False, error=OperationError(code, message))


class ToolDispatcher:
    def __init__(self, registry: ToolRegistry, config: AgentConfig) -> None:
        self._registry = registry
        self._config = config

    async def dispatch(
        self,
        call: ToolCall,
        request: AgentRequest,
        *,
        deadline: float,
        before_execute: Callable[
            [Tool, Mapping[str, JsonValue], ToolContext], Awaitable[ToolResult | None]
        ]
        | None = None,
    ) -> ToolResult:
        # Cooperatively yield even for repeated rejected requests.
        await asyncio.sleep(0)
        check_active(deadline)
        self._registry.freeze()
        tool = self._registry.get(call.name)
        if tool is None:
            return failure(call.id, "unknown_tool", "Tool is not registered.")
        if call.name not in self._config.allowed_tool_names:
            return failure(call.id, "tool_not_allowed", "Tool is not permitted.")
        self._registry.validate_scope(request, call.name)
        operation_deadline = min(
            deadline, asyncio.get_running_loop().time() + self._config.tool_timeout_s
        )
        try:
            check_json_text(call.arguments_json)
            raw = json.loads(
                call.arguments_json,
                parse_constant=_reject_constant,
                object_pairs_hook=_unique_object,
                parse_int=parse_integer,
                parse_float=parse_number,
            )
            if not isinstance(raw, dict):
                raise ValueError("tool arguments must be an object")
            # json.loads can overflow a finite JSON exponent to float infinity.
            json.dumps(raw, allow_nan=False)
            arguments = cast("dict[str, JsonValue]", raw)
        except (ValueError, TypeError, RecursionError):
            return failure(
                call.id, "invalid_arguments", "Arguments must be an unambiguous JSON object."
            )
        if not self._registry.validate_arguments(call.name, arguments):
            return failure(
                call.id,
                "invalid_arguments",
                "Arguments violate the schema or validation resource profile.",
            )
        context = ToolContext(request.task_id, request.user_id, request.conversation_id, call.id)
        detached_arguments = deepcopy(arguments)
        check_active(deadline)
        try:
            async with asyncio.timeout_at(operation_deadline):
                check_active(operation_deadline)
                if before_execute is not None:
                    deferred = await before_execute(tool, detached_arguments, context)
                    if deferred is not None:
                        return self._normalize(call.id, deferred)
                check_active(operation_deadline)
                # Internal built-in transaction; no new public Tool hooks/protocol.
                from ..instructions.skills import LoadSkillTool

                result = (
                    await tool._execute(detached_arguments, context, publish=False)
                    if isinstance(tool, LoadSkillTool)
                    else await tool.execute(detached_arguments, context)
                )
            check_active(deadline)
            if asyncio.get_running_loop().time() >= operation_deadline:
                raise TimeoutError
            accepted = self._normalize(call.id, result)
            if isinstance(tool, LoadSkillTool) and accepted.ok:
                name = detached_arguments.get("name")
                assert isinstance(name, str) and accepted.content is not None
                tool.catalog._publish_activation(name, accepted.content, context)
            return accepted
        except (WorkspaceAccessError, InstructionError):
            raise
        except TimeoutError:
            check_active(deadline)
            return failure(
                call.id, "tool_timeout", "Tool timed out; its external outcome may be unknown."
            )
        except ToolExecutionError as exc:
            return self._normalize(call.id, ToolResult(call.id, False, error=exc.error))
        except Exception:
            return failure(call.id, "tool_failed", "Tool execution failed.")

    def _normalize(self, call_id: str, result: ToolResult) -> ToolResult:
        if not isinstance(result, ToolResult) or result.tool_call_id != call_id:
            return failure(
                call_id, "tool_protocol_error", "Tool returned an invalid result or call ID."
            )
        if not isinstance(result.ok, bool):
            return failure(call_id, "tool_protocol_error", "Tool returned an invalid status.")
        if result.content is not None and not isinstance(result.content, str):
            return failure(call_id, "tool_protocol_error", "Tool result must contain text.")
        try:
            if result.error is not None:
                if not isinstance(result.error, OperationError):
                    raise ValueError("invalid error")
                if not isinstance(result.error.code, str) or not isinstance(
                    result.error.message, str
                ):
                    raise ValueError("invalid error fields")
                if not isinstance(result.error.retryable, bool):
                    raise ValueError("invalid error flag")
                replace(result.error)
            replace(result)
        except (TypeError, ValueError, AttributeError):
            return failure(call_id, "tool_protocol_error", "Tool returned an invalid result.")
        size = len(result.content or "") + len(
            (result.error.code + result.error.message) if result.error else ""
        )
        if size > self._config.max_tool_output_chars:
            return failure(
                call_id, "tool_output_limit", "Tool output exceeds its configured limit."
            )
        return deepcopy(result)
