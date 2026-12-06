"""PostgreSQL history for the console, including Windows with Docker subprocesses."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Coroutine, Sequence
from contextlib import asynccontextmanager
from threading import Thread
from typing import Any

import psycopg

from assistant.core import AgentRequest, AgentResult, ContextSummary, HistorySnapshot, Message

from .database import MemoryDatabase, MemoryDatabaseConfig
from .history import ConversationInfo, PostgresHistoryStore
from .schema import SchemaMismatchError


class _WindowsConsoleHistory(PostgresHistoryStore):
    """Keep psycopg on a selector loop and CLI subprocesses on the main proactor loop."""

    def __init__(self, database: MemoryDatabase, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(database)
        self._loop = loop

    async def on_database_loop[T](self, operation: Coroutine[Any, Any, T]) -> T:
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(operation, self._loop))

    async def load_context_snapshot(self, user_id: str, conversation_id: str) -> HistorySnapshot:
        return await self.on_database_loop(super().load_context_snapshot(user_id, conversation_id))

    async def load_run_messages(self, request: AgentRequest) -> tuple[Message, ...]:
        return await self.on_database_loop(super().load_run_messages(request))

    async def memory_reply(self, request: AgentRequest) -> str | None:
        return await self.on_database_loop(super().memory_reply(request))

    async def count_messages(self, user_id: str, conversation_id: str) -> int:
        return await self.on_database_loop(super().count_messages(user_id, conversation_id))

    async def list_conversations(self, user_id: str, *, limit: int = 20) -> list[ConversationInfo]:
        return await self.on_database_loop(super().list_conversations(user_id, limit=limit))

    async def commit_run(
        self, request: AgentRequest, messages: Sequence[Message], result: AgentResult
    ) -> None:
        await self.on_database_loop(super().commit_run(request, messages, result))

    async def commit_compacted_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
        *,
        expected_revision: str,
        summary_update: ContextSummary | None,
    ) -> None:
        await self.on_database_loop(
            super().commit_compacted_run(
                request,
                messages,
                result,
                expected_revision=expected_revision,
                summary_update=summary_update,
            )
        )


def _run_database_loop(loop: asyncio.AbstractEventLoop) -> None:
    try:
        loop.run_forever()
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


async def _open(database: MemoryDatabase) -> None:
    try:
        await database.open()
    except (psycopg.Error, SchemaMismatchError):
        raise ValueError("Не удалось подключить CLI к PostgreSQL с историей Telegram.") from None


@asynccontextmanager
async def open_console_history(config: MemoryDatabaseConfig) -> AsyncIterator[PostgresHistoryStore]:
    database = MemoryDatabase(config)
    if sys.platform != "win32":
        try:
            await _open(database)
            yield PostgresHistoryStore(database)
        finally:
            await database.close()
        return

    loop = asyncio.SelectorEventLoop()
    thread = Thread(target=_run_database_loop, args=(loop,), name="console-history-db")
    thread.start()
    history = _WindowsConsoleHistory(database, loop)
    try:
        await history.on_database_loop(_open(database))
        yield history
    finally:
        try:
            await history.on_database_loop(database.close())
        finally:
            loop.call_soon_threadsafe(loop.stop)
            await asyncio.to_thread(thread.join)
