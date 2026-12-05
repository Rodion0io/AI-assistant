"""Native tools that expose long-term memory to the agent through the Core registry.

The tools are workspace-free (``workspace_binding`` is ``None``). The owner of the
memory is always ``ToolContext.user_id`` assigned by Harness; the model can never
choose another user. Tool output is JSON and is treated by Core as untrusted data.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Protocol

from assistant.core import (
    JsonValue,
    OperationError,
    Tool,
    ToolContext,
    ToolDefinition,
    ToolResult,
    WorkspaceBinding,
)

from .long_term import (
    ConversationHit,
    MemoryHit,
    MemoryItem,
    MemoryKind,
    MemoryStoreError,
    SaveOutcome,
)

_KINDS: list[JsonValue] = [str(kind) for kind in MemoryKind]


class MemoryBackend(Protocol):
    """Subset of :class:`LongTermMemory` used by the tools (test doubles implement it)."""

    async def save(
        self,
        user_id: str,
        content: str,
        *,
        kind: MemoryKind = ...,
        tags: Sequence[str] = ...,
        importance: float = ...,
        source_conversation_id: str | None = ...,
        source_task_id: str | None = ...,
    ) -> SaveOutcome: ...

    async def search(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = ...,
        kinds: Sequence[MemoryKind] | None = ...,
        tags: Sequence[str] | None = ...,
        touch: bool = ...,
    ) -> list[MemoryHit]: ...

    async def forget(self, user_id: str, memory_id: str) -> bool: ...

    async def search_conversations(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = ...,
        exclude_conversation_id: str | None = ...,
    ) -> list[ConversationHit]: ...


def _ok(context: ToolContext, data: Mapping[str, object]) -> ToolResult:
    return ToolResult(context.tool_call_id, True, json.dumps(data, ensure_ascii=False))


def _fail(context: ToolContext, code: str, message: str) -> ToolResult:
    return ToolResult(context.tool_call_id, False, error=OperationError(code, message))


def _item_json(item: MemoryItem) -> dict[str, object]:
    return {
        "id": item.id,
        "kind": str(item.kind),
        "content": item.content,
        "tags": list(item.tags),
        "importance": round(item.importance, 2),
        "updated_at": item.updated_at.isoformat(timespec="seconds"),
    }


class _MemoryTool:
    def __init__(self, memory: MemoryBackend) -> None:
        self._memory = memory

    @property
    def workspace_binding(self) -> WorkspaceBinding | None:
        return None


class SaveMemoryTool(_MemoryTool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "memory_save",
            "Save a durable fact about the user to long-term memory (preferences, profile, "
            "plans, important events). Save only information that will be useful in future "
            "conversations; one short self-contained statement per call.",
            {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "minLength": 1, "maxLength": 2000},
                    "kind": {"type": "string", "enum": _KINDS},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1, "maxLength": 32},
                        "maxItems": 10,
                    },
                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["content"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        tags = arguments.get("tags", [])
        importance = arguments.get("importance", 0.5)
        try:
            outcome = await self._memory.save(
                context.user_id,
                str(arguments["content"]),
                kind=MemoryKind(str(arguments.get("kind", "fact"))),
                tags=[str(tag) for tag in tags] if isinstance(tags, list) else [],
                importance=float(importance) if isinstance(importance, int | float) else 0.5,
                source_conversation_id=context.conversation_id,
                source_task_id=context.task_id,
            )
        except ValueError as exc:
            return _fail(context, "invalid_memory", str(exc))
        except MemoryStoreError as exc:
            return _fail(context, exc.code, str(exc))
        return _ok(context, {"status": outcome.action, "memory": _item_json(outcome.item)})


class SearchMemoryTool(_MemoryTool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "memory_search",
            "Search the user's long-term memory (hybrid semantic + keyword search). Use before "
            "answering questions that may depend on what the user told you earlier.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 1000},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                    "kind": {"type": "string", "enum": _KINDS},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        limit = arguments.get("limit", 5)
        kind = arguments.get("kind")
        try:
            hits = await self._memory.search(
                context.user_id,
                str(arguments["query"]),
                limit=limit if isinstance(limit, int) else 5,
                kinds=[MemoryKind(kind)] if isinstance(kind, str) else None,
            )
        except MemoryStoreError as exc:
            return _fail(context, exc.code, str(exc))
        return _ok(
            context,
            {
                "results": [
                    {
                        **_item_json(hit.item),
                        "score": round(hit.score, 5),
                        "matched_by": list(hit.matched_by),
                    }
                    for hit in hits
                ]
            },
        )


class ForgetMemoryTool(_MemoryTool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "memory_forget",
            "Delete one item from the user's long-term memory by its id (when the user asks "
            "to forget something or a stored fact became wrong).",
            {
                "type": "object",
                "properties": {"memory_id": {"type": "string", "minLength": 1, "maxLength": 64}},
                "required": ["memory_id"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        try:
            deleted = await self._memory.forget(context.user_id, str(arguments["memory_id"]))
        except MemoryStoreError as exc:
            return _fail(context, exc.code, str(exc))
        if not deleted:
            return _fail(context, "memory_not_found", "No such memory item.")
        return _ok(context, {"status": "deleted", "memory_id": str(arguments["memory_id"])})


class SearchConversationsTool(_MemoryTool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "conversation_search",
            "Keyword search over the user's previous conversations (from any channel). "
            "Returns matching message snippets with conversation ids.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 1000},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        limit = arguments.get("limit", 5)
        try:
            hits = await self._memory.search_conversations(
                context.user_id,
                str(arguments["query"]),
                limit=limit if isinstance(limit, int) else 5,
                exclude_conversation_id=context.conversation_id,
            )
        except MemoryStoreError as exc:
            return _fail(context, exc.code, str(exc))
        return _ok(
            context,
            {
                "results": [
                    {
                        "conversation_id": hit.conversation_id,
                        "role": hit.role,
                        "snippet": hit.snippet,
                        "at": hit.created_at.isoformat(timespec="seconds"),
                    }
                    for hit in hits
                ]
            },
        )


MEMORY_TOOL_NAMES = ("memory_save", "memory_search", "memory_forget", "conversation_search")


def memory_tools(memory: MemoryBackend) -> tuple[Tool, ...]:
    """All memory tools; register them and add MEMORY_TOOL_NAMES to the allowlist."""
    return (
        SaveMemoryTool(memory),
        SearchMemoryTool(memory),
        ForgetMemoryTool(memory),
        SearchConversationsTool(memory),
    )
