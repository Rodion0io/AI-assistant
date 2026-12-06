"""A PostgreSQL FIFO shared by the live workers of the assistant's channels."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import psycopg

from assistant.core import AgentRequest, AgentStatus, HistoryStoreError, OperationError

from ..observability import span
from .database import MemoryDatabaseConfig

logger = logging.getLogger(__name__)
# Let an already running turn finish its Core deadline after a DB disconnect.
_LOST_WORKER_GRACE_SECONDS = 150
_STATUS_NAMES = {
    "queued": "ожидает",
    "running": "выполняется",
    "completed": "выполнена",
    "failed": "ошибка",
    "cancelled": "отменена",
    "interrupted": "прервана",
}


def _lock_key(*parts: str) -> int:
    digest = hashlib.sha256(json.dumps(parts).encode()).digest()
    return int.from_bytes(digest[:8], signed=True)


async def _database_call[T](operation: Callable[[], T]) -> T:
    # A worker thread cannot be interrupted. Join the operation before closing its connection.
    pending = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not pending.cancelled() and pending.exception() is not None:
            logger.warning("Database operation failed while cancelling a queued task")
        raise


def _unavailable() -> HistoryStoreError:
    return HistoryStoreError(OperationError("queue_unavailable", "Очередь задач недоступна."))


def _connect(config: MemoryDatabaseConfig) -> psycopg.Connection[Any]:
    return psycopg.connect(
        config.dsn,
        autocommit=True,
        connect_timeout=5,
        options=f"-c statement_timeout={config.statement_timeout_ms}",
    )


@dataclass(slots=True)
class TaskTicket:
    status: AgentStatus = AgentStatus.FAILED


class _Participant:
    def __init__(self, config: MemoryDatabaseConfig, request: AgentRequest) -> None:
        self.config = config
        self.request = request
        self.dialogue = (request.user_id, request.conversation_id)
        self.dialogue_lock = _lock_key("dialogue-queue", *self.dialogue)
        self.conn: psycopg.Connection[Any] | None = None
        self.enqueued = False

    def enqueue(self) -> None:
        conn = self.conn = _connect(self.config)
        locked = conn.execute(
            "SELECT pg_try_advisory_lock(%s::bigint)",
            (_lock_key("dialogue-task", self.request.task_id),),
        ).fetchone()
        if locked and locked[0]:
            with conn.transaction():
                # Positions are allocated in the same order as enqueue commits for this dialogue.
                conn.execute("SELECT pg_advisory_xact_lock(%s::bigint)", (self.dialogue_lock,))
                cursor = conn.execute(
                    "INSERT INTO dialogue_tasks (task_id, user_id, conversation_id) "
                    "VALUES (%s, %s, %s) ON CONFLICT (task_id) DO NOTHING",
                    (self.request.task_id, *self.dialogue),
                )
                inserted = cursor.rowcount == 1
            self.enqueued = inserted
        if not self.enqueued:
            raise HistoryStoreError(OperationError("task_exists", "Задача уже была принята."))

    def claim(self) -> bool:
        conn = self.conn
        assert conn is not None
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s::bigint)", (self.dialogue_lock,))
            while True:
                head = conn.execute(
                    "SELECT task_id, status, started_at <= clock_timestamp() - "
                    "make_interval(secs => %s) FROM dialogue_tasks WHERE user_id = %s "
                    "AND conversation_id = %s AND status IN ('queued', 'running') "
                    "ORDER BY position LIMIT 1",
                    (_LOST_WORKER_GRACE_SECONDS, *self.dialogue),
                ).fetchone()
                if head is None:
                    raise _unavailable()
                task_id, status, past_grace = head
                if task_id == self.request.task_id:
                    conn.execute(
                        "UPDATE dialogue_tasks SET status = 'running', "
                        "started_at = clock_timestamp() WHERE task_id = %s",
                        (task_id,),
                    )
                    return True
                if status == "running" and not past_grace:
                    return False
                abandoned = conn.execute(
                    "SELECT pg_try_advisory_xact_lock(%s::bigint)",
                    (_lock_key("dialogue-task", task_id),),
                ).fetchone()
                if not abandoned or not abandoned[0]:
                    return False
                conn.execute(
                    "UPDATE dialogue_tasks SET status = 'interrupted', "
                    "finished_at = clock_timestamp() WHERE task_id = %s "
                    "AND status IN ('queued', 'running')",
                    (task_id,),
                )

    def finish(self, status: AgentStatus) -> None:
        if self.conn is None:
            return
        with self.conn:
            if self.enqueued:
                self.conn.execute(
                    "UPDATE dialogue_tasks SET status = %s, finished_at = clock_timestamp() "
                    "WHERE task_id = %s AND status IN ('queued', 'running')",
                    (str(status), self.request.task_id),
                )


class PostgresTaskQueue:
    def __init__(self, config: MemoryDatabaseConfig) -> None:
        self._config = config

    @asynccontextmanager
    async def turn(self, request: AgentRequest) -> AsyncIterator[TaskTicket]:
        worker = _Participant(self._config, request)
        ticket = TaskTicket()
        try:
            with span("queue.wait", {"task_id": request.task_id}):
                await _database_call(worker.enqueue)
                while not await _database_call(worker.claim):  # noqa: ASYNC110 - PG FIFO
                    await asyncio.sleep(0.25)
            yield ticket
        except asyncio.CancelledError:
            ticket.status = AgentStatus.CANCELLED
            raise
        except psycopg.Error:
            raise _unavailable() from None
        finally:
            try:
                await _database_call(lambda: worker.finish(ticket.status))
            except psycopg.Error:
                # The next worker can mark an abandoned row after the previous session is gone.
                logger.warning("Could not finish queued task %s", request.task_id)

    async def describe(self, user_id: str, conversation_id: str) -> str:
        def read() -> str:
            with _connect(self._config) as conn:
                rows = conn.execute(
                    "SELECT task_id, status FROM dialogue_tasks WHERE user_id = %s "
                    "AND conversation_id = %s ORDER BY position DESC LIMIT 10",
                    (user_id, conversation_id),
                ).fetchall()
            if not rows:
                return "В этом диалоге пока нет задач."
            return "Последние задачи диалога:\n" + "\n".join(
                f"• {task_id[:8]} — {_STATUS_NAMES[status]}" for task_id, status in rows
            )

        try:
            return await _database_call(read)
        except psycopg.Error:
            raise _unavailable() from None
