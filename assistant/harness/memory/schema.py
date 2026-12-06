"""PostgreSQL + pgvector schema of the memory subsystem and its idempotent migration.

Short-term memory: append-only conversation messages, committed runs (idempotency
by task_id), a revision counter for CAS and a separate compaction summary.
Long-term memory: user-scoped memory items with an embedding (vector search),
a full-text vector (lexical search), importance, tags and access statistics.
"""

from __future__ import annotations

from typing import Any

from psycopg import AsyncConnection

SCHEMA_VERSION = 1

# Mixed Russian/English content: both stemmers contribute lexemes.
TSV_EXPRESSION = "to_tsvector('russian', {col}) || to_tsvector('english', {col})"

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memory_settings (
    key text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    user_id text NOT NULL,
    conversation_id text NOT NULL,
    revision bigint NOT NULL DEFAULT 0,
    message_count integer NOT NULL DEFAULT 0,
    summary_end integer,
    summary_checksum text,
    summary_content text,
    title text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, conversation_id),
    CHECK ((summary_end IS NULL) = (summary_content IS NULL))
);

CREATE INDEX IF NOT EXISTS conversations_recent
    ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS conversation_messages (
    user_id text NOT NULL,
    conversation_id text NOT NULL,
    seq integer NOT NULL,
    task_id text NOT NULL,
    role text NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
    content text,
    tool_calls jsonb NOT NULL DEFAULT '[]'::jsonb,
    tool_call_id text,
    created_at timestamptz NOT NULL DEFAULT now(),
    content_tsv tsvector GENERATED ALWAYS AS (
        TSV_MESSAGE
    ) STORED,
    PRIMARY KEY (user_id, conversation_id, seq),
    FOREIGN KEY (user_id, conversation_id)
        REFERENCES conversations (user_id, conversation_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS conversation_messages_tsv
    ON conversation_messages USING gin (content_tsv);

CREATE TABLE IF NOT EXISTS agent_runs (
    task_id text PRIMARY KEY,
    user_id text NOT NULL,
    conversation_id text NOT NULL,
    api text NOT NULL CHECK (api IN ('legacy', 'compacted')),
    payload_sha256 text NOT NULL,
    status text NOT NULL,
    result_text text,
    error_code text,
    first_seq integer NOT NULL,
    message_count integer NOT NULL,
    committed_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (user_id, conversation_id)
        REFERENCES conversations (user_id, conversation_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dialogue_tasks (
    position bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    task_id text NOT NULL UNIQUE,
    user_id text NOT NULL,
    conversation_id text NOT NULL,
    status text NOT NULL DEFAULT 'queued' CHECK (
        status IN ('queued', 'running', 'completed', 'failed', 'cancelled', 'interrupted')
    ),
    queued_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    started_at timestamptz,
    finished_at timestamptz
);

CREATE INDEX IF NOT EXISTS dialogue_tasks_pending
    ON dialogue_tasks (user_id, conversation_id, position)
    WHERE status IN ('queued', 'running');

CREATE INDEX IF NOT EXISTS dialogue_tasks_recent
    ON dialogue_tasks (user_id, conversation_id, position DESC);

CREATE TABLE IF NOT EXISTS memory_items (
    id uuid PRIMARY KEY,
    user_id text NOT NULL,
    kind text NOT NULL,
    content text NOT NULL,
    content_hash text NOT NULL,
    tags text[] NOT NULL DEFAULT '{}',
    importance real NOT NULL DEFAULT 0.5 CHECK (importance >= 0 AND importance <= 1),
    source_conversation_id text,
    source_task_id text,
    embedding vector(DIMENSIONS),
    embedding_model text,
    content_tsv tsvector GENERATED ALWAYS AS (TSV_MEMORY) STORED,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    last_accessed_at timestamptz,
    access_count integer NOT NULL DEFAULT 0,
    deleted_at timestamptz
);

CREATE UNIQUE INDEX IF NOT EXISTS memory_items_unique_content
    ON memory_items (user_id, content_hash) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS memory_items_user_recent
    ON memory_items (user_id, created_at DESC) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS memory_items_tsv
    ON memory_items USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS memory_items_tags
    ON memory_items USING gin (tags);
CREATE INDEX IF NOT EXISTS memory_items_embedding_hnsw
    ON memory_items USING hnsw (embedding vector_cosine_ops);
"""


class SchemaMismatchError(RuntimeError):
    """Existing database was created for another embedding dimension or schema."""


def schema_sql(dimensions: int) -> str:
    if (
        isinstance(dimensions, bool)
        or not isinstance(dimensions, int)
        or not 0 < dimensions <= 2000
    ):
        # HNSW indexes support up to 2000 dimensions for the vector type.
        raise ValueError("Embedding dimensions must be between 1 and 2000.")
    return (
        _SCHEMA.replace("DIMENSIONS", str(dimensions))
        .replace("TSV_MESSAGE", TSV_EXPRESSION.format(col="coalesce(content, '')"))
        .replace("TSV_MEMORY", TSV_EXPRESSION.format(col="content"))
    )


async def apply_schema(conn: AsyncConnection[Any], dimensions: int) -> None:
    """Create or verify the schema in one transaction (safe to run on every start)."""

    sql = schema_sql(dimensions)
    async with conn.transaction():
        # Serialize concurrent migrations of several workers.
        await conn.execute("SELECT pg_advisory_xact_lock(724100001)")
        # Built only from constants and a validated integer: safe to execute as a literal.
        await conn.execute(sql)
        cursor = await conn.execute(
            "SELECT key, value FROM memory_settings WHERE key IN ('schema_version', 'dimensions')"
        )
        rows = await cursor.fetchall()
        settings = {str(row[0]): str(row[1]) for row in rows}
        if not settings:
            await conn.execute(
                "INSERT INTO memory_settings (key, value) VALUES "
                "('schema_version', %s), ('dimensions', %s)",
                (str(SCHEMA_VERSION), str(dimensions)),
            )
            return
        if settings.get("dimensions") != str(dimensions):
            raise SchemaMismatchError(
                "Memory database uses embedding dimension "
                f"{settings.get('dimensions')}, configuration requests {dimensions}."
            )
        if settings.get("schema_version") != str(SCHEMA_VERSION):
            raise SchemaMismatchError("Unsupported memory schema version.")
