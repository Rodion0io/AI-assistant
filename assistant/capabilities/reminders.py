"""Persistent per-owner reminders with an atomic claim for desktop delivery."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from assistant.core import JsonValue, Tool, ToolContext

from .tools import (
    Arguments,
    CapabilityError,
    CapabilityTool,
    argument_text,
    text_property,
    timestamp,
)

_LOG = logging.getLogger(__name__)
_MAX_ATTEMPTS = 3
_LEASE_SECONDS = 30
Notify = Callable[[str], Awaitable[None]]


class Reminders:
    def __init__(self, path: Path) -> None:
        self._path = path

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=3)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    async def initialize(self) -> None:
        def initialize() -> None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._db() as db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS reminders (
                        id TEXT PRIMARY KEY, owner TEXT NOT NULL, task TEXT NOT NULL,
                        call TEXT NOT NULL, due_at REAL NOT NULL, message TEXT NOT NULL,
                        attempts INTEGER NOT NULL DEFAULT 0, delivered INTEGER NOT NULL DEFAULT 0,
                        cancelled INTEGER NOT NULL DEFAULT 0, claim TEXT,
                        lease_until REAL NOT NULL DEFAULT 0,
                        UNIQUE (owner, task, call)
                    )
                """)
                db.execute("""
                    CREATE INDEX IF NOT EXISTS reminder_delivery
                    ON reminders(owner, delivered, cancelled, due_at)
                """)

        await asyncio.to_thread(initialize)

    def _save(self, context: ToolContext, due: float, message: str) -> str:
        with self._db() as db:
            scope = (context.user_id, context.task_id, context.tool_call_id)
            db.execute(
                """
                INSERT INTO reminders(id, owner, task, call, due_at, message)
                VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (owner, task, call) DO NOTHING
            """,
                (uuid4().hex, *scope, due, message),
            )
            row = db.execute(
                """
                SELECT id, due_at, message FROM reminders WHERE owner=? AND task=? AND call=?
            """,
                scope,
            ).fetchone()
            if row["due_at"] != due or row["message"] != message:
                raise CapabilityError(
                    "reminder_conflict", "This tool call already created a different reminder."
                )
            return str(row["id"])

    def _list(self, owner: str) -> list[JsonValue]:
        with self._db() as db:
            rows = db.execute(
                """
                SELECT id, due_at, message, delivered, cancelled, attempts, lease_until
                FROM reminders WHERE owner=? ORDER BY delivered, cancelled, due_at LIMIT 24
            """,
                (owner,),
            ).fetchall()
        now = datetime.now(UTC).timestamp()
        reminders: list[JsonValue] = []
        for row in rows:
            status = "pending"
            if row["delivered"]:
                status = "delivered"
            elif row["cancelled"]:
                status = "cancelled"
            elif row["lease_until"] > now:
                status = "delivery_in_progress"
            elif row["attempts"] >= _MAX_ATTEMPTS:
                status = "failed"
            reminders.append(
                {
                    "id": row["id"],
                    "message": row["message"],
                    "status": status,
                    "at": datetime.fromtimestamp(row["due_at"], UTC).isoformat(),
                }
            )
        return reminders

    def _cancel(self, owner: str, reminder_id: str) -> bool:
        with self._db() as db:
            changed = db.execute(
                """
                UPDATE reminders SET cancelled=1
                WHERE owner=? AND id=? AND delivered=0 AND cancelled=0 AND lease_until<=?
            """,
                (owner, reminder_id, datetime.now(UTC).timestamp()),
            ).rowcount
        return changed == 1

    def _claim(self, owner: str, token: str) -> tuple[str, str] | None:
        now = datetime.now(UTC).timestamp()
        with self._db() as db:
            row = db.execute(
                """
                UPDATE reminders SET claim=?, attempts=attempts+1, lease_until=?
                WHERE id=(
                    SELECT id FROM reminders
                    WHERE owner=? AND delivered=0 AND cancelled=0
                    AND due_at<=? AND lease_until<=? AND attempts<?
                    ORDER BY due_at, id LIMIT 1
                )
                RETURNING id, message
            """,
                (token, now + _LEASE_SECONDS, owner, now, now, _MAX_ATTEMPTS),
            ).fetchone()
            return (str(row["id"]), str(row["message"])) if row else None

    def _delivered(self, reminder_id: str, token: str) -> None:
        with self._db() as db:
            db.execute(
                """
                UPDATE reminders SET delivered=1, claim=NULL, lease_until=0 WHERE id=? AND claim=?
            """,
                (reminder_id, token),
            )

    async def dispatch_due(self, owner: str, notify: Notify) -> None:
        for _ in range(8):
            token = uuid4().hex
            reminder = await asyncio.to_thread(self._claim, owner, token)
            if reminder is None:
                return
            reminder_id, message = reminder
            try:
                async with asyncio.timeout(10):
                    await notify(message)
            except (OSError, TimeoutError):
                _LOG.warning("Desktop notification failed for reminder %s", reminder_id)
            else:
                await asyncio.to_thread(self._delivered, reminder_id, token)

    def tools(self) -> tuple[Tool, ...]:
        async def schedule(args: Arguments, context: ToolContext) -> dict[str, JsonValue]:
            due = timestamp(argument_text(args, "at")).astimezone(UTC)
            if not datetime.now(UTC) < due <= datetime.now(UTC) + timedelta(days=366):
                raise CapabilityError(
                    "invalid_reminder_time", "Choose a future time within the next year."
                )
            message = argument_text(args, "message")
            if len(message) > 400 or any(
                ord(char) < 32 and char not in "\t\n\r" for char in message
            ):
                raise CapabilityError(
                    "invalid_reminder_message", "Use up to 400 characters of plain text."
                )
            reminder_id = await asyncio.to_thread(self._save, context, due.timestamp(), message)
            return {"id": reminder_id, "status": "scheduled", "at": due.isoformat()}

        async def listing(_: Arguments, context: ToolContext) -> dict[str, JsonValue]:
            return {"reminders": await asyncio.to_thread(self._list, context.user_id)}

        async def cancel(args: Arguments, context: ToolContext) -> dict[str, JsonValue]:
            reminder_id = argument_text(args, "id")
            cancelled = await asyncio.to_thread(self._cancel, context.user_id, reminder_id)
            if not cancelled:
                raise CapabilityError(
                    "reminder_unavailable", "No cancellable reminder with that ID."
                )
            return {"id": reminder_id, "status": "cancelled"}

        return (
            CapabilityTool(
                "reminder_schedule",
                "Schedule one desktop notification when explicitly requested. "
                "Use an ISO timestamp with an explicit UTC offset.",
                {"at": text_property(45), "message": text_property(400)},
                ["at", "message"],
                schedule,
            ),
            CapabilityTool("reminder_list", "List the owner's local reminders.", {}, [], listing),
            CapabilityTool(
                "reminder_cancel",
                "Cancel a local reminder when explicitly requested.",
                {"id": text_property(32)},
                ["id"],
                cancel,
            ),
        )
