"""Memory of the assistant (Harness).

* short-term: :class:`PostgresHistoryStore` — durable dialogue history shared by all
  channels, compaction summary, CAS and idempotent commits (Core contracts);
* long-term: :class:`LongTermMemory` — user facts with hybrid vector + full-text
  retrieval, episodic search over past dialogues, and agent tools.
"""

from .database import MemoryDatabase, MemoryDatabaseConfig
from .history import ConversationInfo, PostgresHistoryStore
from .long_term import (
    ConversationHit,
    LongTermMemory,
    MemoryHit,
    MemoryItem,
    MemoryKind,
    MemoryStoreError,
    RetrievalConfig,
    SaveOutcome,
)
from .schema import SchemaMismatchError, apply_schema
from .tools import MEMORY_TOOL_NAMES, MemoryBackend, memory_tools

__all__ = [
    "MEMORY_TOOL_NAMES",
    "ConversationHit",
    "ConversationInfo",
    "LongTermMemory",
    "MemoryBackend",
    "MemoryDatabase",
    "MemoryDatabaseConfig",
    "MemoryHit",
    "MemoryItem",
    "MemoryKind",
    "MemoryStoreError",
    "PostgresHistoryStore",
    "RetrievalConfig",
    "SaveOutcome",
    "SchemaMismatchError",
    "apply_schema",
    "memory_tools",
]
