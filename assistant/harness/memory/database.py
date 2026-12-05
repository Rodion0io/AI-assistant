"""Connection pool and configuration of the memory database."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Self

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from .schema import apply_schema


@dataclass(frozen=True, slots=True)
class MemoryDatabaseConfig:
    """``dsn`` is a secret (contains the password): it is excluded from repr."""

    dsn: str = field(repr=False)
    embedding_dimensions: int = 768
    min_pool_size: int = 1
    max_pool_size: int = 10
    statement_timeout_ms: int = 10_000

    def __post_init__(self) -> None:
        if not isinstance(self.dsn, str) or not self.dsn.strip():
            raise ValueError("Memory database DSN must not be blank.")
        for name in ("embedding_dimensions", "min_pool_size", "max_pool_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.min_pool_size > self.max_pool_size:
            raise ValueError("min_pool_size must not exceed max_pool_size.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> MemoryDatabaseConfig:
        source = os.environ if env is None else env
        dsn = source.get("ASSISTANT_MEMORY_DATABASE_URL", "").strip()
        if not dsn:
            raise ValueError("Missing memory settings: ASSISTANT_MEMORY_DATABASE_URL")
        try:
            dimensions = int(source.get("ASSISTANT_EMBEDDING_DIMENSIONS", "768"))
        except ValueError:
            raise ValueError("ASSISTANT_EMBEDDING_DIMENSIONS must be an integer.") from None
        return cls(dsn=dsn, embedding_dimensions=dimensions)


class MemoryDatabase:
    """Owns the async connection pool; ``open()`` also applies the schema."""

    def __init__(self, config: MemoryDatabaseConfig) -> None:
        self.config = config
        self._pool: AsyncConnectionPool[AsyncConnection[Any]] = AsyncConnectionPool(
            config.dsn,
            min_size=config.min_pool_size,
            max_size=config.max_pool_size,
            open=False,
            kwargs={
                "autocommit": True,
                "options": f"-c statement_timeout={config.statement_timeout_ms}",
            },
        )

    async def open(self, *, migrate: bool = True) -> None:
        await self._pool.open(wait=True, timeout=30)
        if migrate:
            async with self._pool.connection() as conn:
                await apply_schema(conn, self.config.embedding_dimensions)

    async def close(self) -> None:
        await self._pool.close()

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[Any]]:
        async with self._pool.connection() as conn:
            yield conn
