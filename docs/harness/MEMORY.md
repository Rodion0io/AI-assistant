# Память (Harness)

Пошаговый запуск и проверка: [RUNNING.md](RUNNING.md).

Пакет [assistant/harness/memory](../../assistant/harness/memory), хранилище — PostgreSQL 16 + pgvector (сервис `memory-db` в [compose.gateway.yaml](../../compose.gateway.yaml), отдельная от LiteLLM база).

## Краткосрочная память — контекст диалога

`PostgresHistoryStore` — production-реализация `CompactingHistoryStore` из Core:

- история append-only (`conversation_messages`), summary compaction хранится отдельно (`conversations.summary_*`), исходные сообщения не заменяются;
- `task_id` — глобальный ключ идемпотентности для обоих API: идентичный повтор — no-op (даже после смены ревизии), другой payload — `HistoryConflictError`;
- CAS ревизии для новых задач, append, результат и summary публикуются одной транзакцией под блокировкой строки диалога — коммиты одного диалога сериализуются, сбой не публикует ничего;
- проверки связности истории и checksum summary используют те же функции, что и Agent Loop Core;
- ошибки БД наружу только как безопасные `history_unavailable` без DSN/SQL;
- `list_conversations(user_id)` — недавние диалоги пользователя: история общая для всех каналов, поэтому начатое в Telegram продолжается в CLI.

Окно контекста и compaction делает Core (`AgentConfig.context`); хранилище обеспечивает их гарантии.

## Долговременная память

`LongTermMemory` — факты о пользователе (`memory_items`): вид (`fact`, `preference`, `profile`, `event`, `task`, `note`), теги, важность, источник (диалог и задача), статистика обращений, мягкое удаление.

Поиск гибридный, не только векторный:

1. **векторный** — косинусное расстояние по HNSW-индексу pgvector, эмбеддинги только через шлюз;
2. **полнотекстовый** — `tsvector` PostgreSQL (русский + английский стемминг): точные имена, числа, редкие слова;
3. **слияние** — Reciprocal Rank Fusion двух списков, затем вес важности и свежести (экспоненциальное затухание, half-life 90 дней);
4. **эпизодическая память** — полнотекстовый поиск по сохранённым диалогам пользователя (`search_conversations`) со сниппетами.

Дополнительно: дедупликация (тот же текст → `duplicate`; почти тот же по эмбеддингу ≥ 0.95 → `updated`, новая версия факта), квота записей на пользователя, сериализация записи одного пользователя, деградация при недоступном шлюзе (запись без вектора, поиск только полнотекстовый) и `reindex_missing_embeddings()` для догоняющей индексации.

### Использование агентом

- Инструменты (`memory_tools`): `memory_save`, `memory_search`, `memory_forget`, `conversation_search`. Владелец всегда `ToolContext.user_id` из Harness — модель не может указать чужого пользователя (`additionalProperties: false`).
- Автоматический recall: [harness/agent.py](../../assistant/harness/agent.py) перед запуском находит релевантные записи и добавляет их в инструкции блоком `<long_term_memory trust="untrusted_data">` — как данные, не как инструкции.

## Настройка

```bash
ASSISTANT_MEMORY_DATABASE_URL=postgresql://assistant:<pwd>@127.0.0.1:5433/assistant
ASSISTANT_EMBEDDING_MODEL=assistant-embedding
ASSISTANT_EMBEDDING_DIMENSIONS=768      # nomic-embed-text
```

Схема применяется идемпотентно при `MemoryDatabase.open()` (advisory lock против гонки воркеров). Размерность эмбеддингов фиксируется в `memory_settings`; при смене модели с другой размерностью открытие завершается `SchemaMismatchError`.

```python
from assistant.harness.agent import run_agent
from assistant.harness.gateway import EmbeddingsConfig, GatewayConfig, GatewayEmbeddingsClient
from assistant.harness.memory import (
    LongTermMemory,
    MemoryDatabase,
    MemoryDatabaseConfig,
    PostgresHistoryStore,
)

async with (
    MemoryDatabase(MemoryDatabaseConfig.from_env()) as db,
    GatewayEmbeddingsClient(EmbeddingsConfig.from_env()) as embedder,
):
    result = await run_agent(
        request,
        PostgresHistoryStore(db),
        gateway_config=GatewayConfig.from_env(),
        long_term=LongTermMemory(db, embedder),
    )
```

## Отклонения от стека и открытые вопросы

- Добавлены `psycopg[binary]==3.3.9` и `psycopg-pool==3.3.3` (psycopg 3 есть в утверждённом стеке Harness).
- SQLAlchemy/Alembic не использованы: схема — один идемпотентный SQL-скрипт с версией в `memory_settings`. Если команда настаивает на Alembic, скрипт переносится в первую миграцию без изменений.
- Порог `min_similarity` (0.35) зависит от модели эмбеддингов и подбирается на реальных данных.
