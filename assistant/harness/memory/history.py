"""Short-term memory: PostgreSQL implementation of Core ``CompactingHistoryStore``.

Semantics follow the Core contract (see docs/core/CONTEXT_MANAGEMENT.md):

* original messages are append-only; the compaction summary is stored separately;
* ``task_id`` is a global idempotency key shared by both commit APIs: an identical
  payload is a successful no-op, a different payload is ``HistoryConflictError``;
* a new commit checks the revision (CAS) and increments it; everything is published
  in one transaction under a row lock of the conversation, so commits of one
  conversation are serialized and a failure publishes nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from assistant.core import (
    AgentRequest,
    AgentResult,
    ContextSummary,
    HistoryConflictError,
    HistorySnapshot,
    HistoryStoreError,
    Message,
    MessageRole,
    OperationError,
    ToolCall,
)

# Trusted Harness reuses Core's own validators so that history coherence and the
# summary checksum algorithm cannot diverge from what the Agent Loop produces.
from assistant.core.context import validate_history
from assistant.core.context_management import validate_summary

from ..observability import span
from .commands import memory_command
from .database import MemoryDatabase
from .long_term import LongTermMemory
from .task_queue import PostgresTaskQueue


def _unavailable() -> HistoryStoreError:
    return HistoryStoreError(
        OperationError("history_unavailable", "History storage is unavailable.", retryable=True)
    )


def _conflict(
    code: str = "history_conflict", message: str = "Task already committed."
) -> HistoryConflictError:
    return HistoryConflictError(OperationError(code, message))


def _invalid(code: str, message: str) -> HistoryStoreError:
    return HistoryStoreError(OperationError(code, message))


def _plain(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def payload_sha256(api: str, *parts: object) -> str:
    """Deterministic hash of a commit payload (dataclasses, enums as strings)."""

    raw = json.dumps(
        [api, *(_plain(part) for part in parts)],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _row_to_message(role: str, content: str | None, calls: object, call_id: str | None) -> Message:
    tool_calls: list[ToolCall] = []
    if isinstance(calls, list):
        for item in calls:
            if not isinstance(item, dict):
                raise ValueError("invalid stored tool call")
            tool_calls.append(ToolCall(item["id"], item["name"], item["arguments_json"]))
    return Message(MessageRole(role), content, tuple(tool_calls), call_id)


def _calls_json(message: Message) -> Jsonb:
    return Jsonb(
        [
            {"id": call.id, "name": call.name, "arguments_json": call.arguments_json}
            for call in message.tool_calls
        ]
    )


@dataclass(frozen=True, slots=True)
class ConversationInfo:
    conversation_id: str
    message_count: int
    title: str | None
    updated_at: datetime


class PostgresHistoryStore:
    """Durable conversation history shared by all user channels (CLI, Telegram, ...)."""

    def __init__(self, database: MemoryDatabase) -> None:
        self._db = database
        self._memory = LongTermMemory(database, embedder=None)
        self.queue = PostgresTaskQueue(database.config)

    async def memory_reply(self, request: AgentRequest) -> str | None:
        return await memory_command(self._memory, request)

    @asynccontextmanager
    async def _connection(self, operation: str) -> AsyncIterator[psycopg.AsyncConnection[Any]]:
        with span(operation, {"db.system.name": "postgresql"}):
            async with self._db.connection() as conn:
                yield conn

    # ------------------------------------------------------------------ reads
    async def count_messages(self, user_id: str, conversation_id: str) -> int:
        """Return the number of original messages stored for one dialogue."""
        try:
            async with self._connection("history.count") as conn:
                cursor = await conn.execute(
                    "SELECT message_count FROM conversations "
                    "WHERE user_id = %s AND conversation_id = %s",
                    (user_id, conversation_id),
                )
                row = await cursor.fetchone()
        except psycopg.Error:
            raise _unavailable() from None
        return int(row[0]) if row is not None else 0

    async def load_history(self, user_id: str, conversation_id: str) -> Sequence[Message]:
        return (await self.load_context_snapshot(user_id, conversation_id)).messages

    async def load_run_messages(self, request: AgentRequest) -> tuple[Message, ...]:
        try:
            async with self._connection("history.load_run") as conn:
                cursor = await conn.execute(
                    "SELECT role, content, tool_calls, tool_call_id FROM conversation_messages "
                    "WHERE user_id = %s AND conversation_id = %s AND task_id = %s ORDER BY seq",
                    (request.user_id, request.conversation_id, request.task_id),
                )
                return tuple(_row_to_message(*row) for row in await cursor.fetchall())
        except psycopg.Error:
            raise _unavailable() from None

    async def load_context_snapshot(self, user_id: str, conversation_id: str) -> HistorySnapshot:
        try:
            async with self._connection("history.load") as conn:
                async with conn.transaction():
                    # One consistent snapshot of history, revision and summary.
                    await conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                    cursor = await conn.execute(
                        "SELECT revision, summary_end, summary_checksum, summary_content "
                        "FROM conversations WHERE user_id = %s AND conversation_id = %s",
                        (user_id, conversation_id),
                    )
                    header = await cursor.fetchone()
                    cursor = await conn.execute(
                        "SELECT role, content, tool_calls, tool_call_id "
                        "FROM conversation_messages "
                        "WHERE user_id = %s AND conversation_id = %s ORDER BY seq",
                        (user_id, conversation_id),
                    )
                    rows = await cursor.fetchall()
        except psycopg.Error:
            raise _unavailable() from None
        try:
            messages = tuple(_row_to_message(*row) for row in rows)
            if header is None:
                return HistorySnapshot(messages, "0", None)
            revision, end, checksum, content = header
            summary = (
                ContextSummary(user_id, conversation_id, end, checksum, content)
                if end is not None
                else None
            )
            return HistorySnapshot(messages, str(revision), summary)
        except (ValueError, KeyError, TypeError):
            raise _invalid("invalid_history", "Stored history is corrupted.") from None

    async def list_conversations(self, user_id: str, *, limit: int = 20) -> list[ConversationInfo]:
        """Recent conversations of a user, for continuing a dialogue in another channel."""
        try:
            async with self._db.connection() as conn:
                cursor = await conn.execute(
                    "SELECT conversation_id, message_count, title, updated_at FROM conversations "
                    "WHERE user_id = %s ORDER BY updated_at DESC LIMIT %s",
                    (user_id, max(1, min(limit, 200))),
                )
                rows = await cursor.fetchall()
        except psycopg.Error:
            raise _unavailable() from None
        return [ConversationInfo(*row) for row in rows]

    # ----------------------------------------------------------------- writes

    async def commit_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
    ) -> None:
        await self._commit(
            "legacy",
            request,
            tuple(messages),
            result,
            expected_revision=None,
            summary_update=None,
        )

    async def commit_compacted_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
        *,
        expected_revision: str,
        summary_update: ContextSummary | None,
    ) -> None:
        await self._commit(
            "compacted",
            request,
            tuple(messages),
            result,
            expected_revision=expected_revision,
            summary_update=summary_update,
        )

    async def _commit(
        self,
        api: str,
        request: AgentRequest,
        messages: tuple[Message, ...],
        result: AgentResult,
        *,
        expected_revision: str | None,
        summary_update: ContextSummary | None,
    ) -> None:
        if result.task_id != request.task_id:
            raise _invalid("task_mismatch", "Result belongs to another task.")
        try:
            validate_history(messages)
        except ValueError:
            raise _invalid("invalid_history", "Run messages are incoherent.") from None
        parts: list[object] = [request, list(messages), result]
        if api == "compacted":
            parts += [expected_revision, summary_update]
        digest = payload_sha256(api, *parts)
        try:
            async with self._connection("history.commit") as conn:
                async with conn.transaction():
                    await self._commit_locked(
                        conn,
                        api,
                        digest,
                        request,
                        messages,
                        result,
                        expected_revision=expected_revision,
                        summary_update=summary_update,
                    )
        except (HistoryStoreError, HistoryConflictError):
            raise
        except psycopg.errors.UniqueViolation:
            # A concurrent commit of the same task_id won the race.
            raise _conflict() from None
        except psycopg.Error:
            raise _unavailable() from None

    async def _commit_locked(
        self,
        conn: psycopg.AsyncConnection[Any],
        api: str,
        digest: str,
        request: AgentRequest,
        messages: tuple[Message, ...],
        result: AgentResult,
        *,
        expected_revision: str | None,
        summary_update: ContextSummary | None,
    ) -> None:
        user_id, conversation_id = request.user_id, request.conversation_id
        # Idempotency first: identical retry succeeds even after the revision changed.
        cursor = await conn.execute(
            "SELECT api, payload_sha256 FROM agent_runs WHERE task_id = %s", (request.task_id,)
        )
        existing = await cursor.fetchone()
        if existing is not None:
            if tuple(existing) != (api, digest):
                raise _conflict()
            return

        await conn.execute(
            "INSERT INTO conversations (user_id, conversation_id, title) VALUES (%s, %s, %s) "
            "ON CONFLICT DO NOTHING",
            (user_id, conversation_id, request.text[:120]),
        )
        cursor = await conn.execute(
            "SELECT revision, message_count FROM conversations "
            "WHERE user_id = %s AND conversation_id = %s FOR UPDATE",
            (user_id, conversation_id),
        )
        locked = await cursor.fetchone()
        assert locked is not None
        revision, count = int(locked[0]), int(locked[1])
        # Re-check after acquiring the lock: a concurrent commit may have finished.
        cursor = await conn.execute(
            "SELECT api, payload_sha256 FROM agent_runs WHERE task_id = %s", (request.task_id,)
        )
        existing = await cursor.fetchone()
        if existing is not None:
            if tuple(existing) != (api, digest):
                raise _conflict()
            return
        if expected_revision is not None and expected_revision != str(revision):
            raise _conflict("revision_conflict", "History revision changed.")

        cursor = await conn.execute(
            "SELECT role, content, tool_calls, tool_call_id FROM conversation_messages "
            "WHERE user_id = %s AND conversation_id = %s ORDER BY seq",
            (user_id, conversation_id),
        )
        stored = tuple(_row_to_message(*row) for row in await cursor.fetchall())
        combined = stored + messages
        try:
            validate_history(combined)
        except ValueError:
            raise _invalid("invalid_history", "Run does not continue stored history.") from None
        if summary_update is not None:
            try:
                validate_summary(summary_update, request, combined)
            except ValueError:
                raise _invalid("invalid_summary", "Summary does not match history.") from None

        if messages:
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO conversation_messages "
                    "(user_id, conversation_id, seq, task_id, role, content, tool_calls, "
                    "tool_call_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (
                            user_id,
                            conversation_id,
                            count + offset,
                            request.task_id,
                            str(message.role),
                            message.content,
                            _calls_json(message),
                            message.tool_call_id,
                        )
                        for offset, message in enumerate(messages)
                    ],
                )
        await conn.execute(
            "INSERT INTO agent_runs (task_id, user_id, conversation_id, api, payload_sha256, "
            "status, result_text, error_code, first_seq, message_count) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                request.task_id,
                user_id,
                conversation_id,
                api,
                digest,
                str(result.status),
                result.text,
                result.error.code if result.error is not None else None,
                count,
                len(messages),
            ),
        )
        if summary_update is not None:
            await conn.execute(
                "UPDATE conversations SET revision = revision + 1, message_count = %s, "
                "summary_end = %s, summary_checksum = %s, summary_content = %s, "
                "updated_at = now() WHERE user_id = %s AND conversation_id = %s",
                (
                    count + len(messages),
                    summary_update.end,
                    summary_update.source_checksum,
                    summary_update.content,
                    user_id,
                    conversation_id,
                ),
            )
        else:
            await conn.execute(
                "UPDATE conversations SET revision = revision + 1, message_count = %s, "
                "updated_at = now() WHERE user_id = %s AND conversation_id = %s",
                (count + len(messages), user_id, conversation_id),
            )
