# Запуск и проверка шлюза и памяти

Пошаговая инструкция: от пустой машины до проверки LLM-шлюза и памяти. Подробности компонентов: [GATEWAY.md](GATEWAY.md), [MEMORY.md](MEMORY.md).

## 0. Требования

- Docker с Docker Compose;
- Python 3.12 и uv (версия указана в `pyproject.toml`);
- [Ollama](https://ollama.com) на хосте (порт 11434) с моделями:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

`nomic-embed-text` нужна для эмбеддингов памяти: генеративные модели qwen3 в Ollama эмбеддинги не отдают.

## 1. Настройка окружения

```bash
cp .env.example .env
```

В `.env` замените все значения `change-me-...` на свои длинные случайные строки (например, `openssl rand -hex 24`):

| Переменная | Назначение |
| --- | --- |
| `LITELLM_DB_PASSWORD` | Пароль БД LiteLLM (учёт расходов, ключи) |
| `LITELLM_MASTER_KEY` | Мастер-ключ шлюза, только для администрирования; начинается с `sk-` |
| `MEMORY_DB_PASSWORD` | Пароль БД памяти |
| `ASSISTANT_MEMORY_DATABASE_URL` | Строка подключения к БД памяти; пароль тот же, что в `MEMORY_DB_PASSWORD` |
| `ASSISTANT_LLM_API_KEY` | Виртуальный ключ агента; создаётся на шаге 3 |

`.env` в `.gitignore`: не коммитьте его.

## 2. Запуск инфраструктуры

```bash
docker compose -f compose.gateway.yaml --env-file .env up -d
docker compose -f compose.gateway.yaml ps
```

Поднимаются три сервиса: `litellm-db` (PostgreSQL шлюза), `litellm` (шлюз на `127.0.0.1:4000`) и `memory-db` (PostgreSQL + pgvector на `127.0.0.1:5433`). Первый старт LiteLLM занимает до минуты: применяются миграции его БД.

Установите зависимости и загрузите переменные в текущий терминал:

```bash
uv sync --locked
set -a && source .env && set +a
```

Команду `set -a && source .env && set +a` повторяйте в каждом новом терминале и после каждого изменения `.env`.

## 3. Проверка шлюза

```bash
uv run python -m assistant.harness.gateway health
uv run python -m assistant.harness.gateway models
```

Ожидается `gateway: alive` и три модели: `assistant-default`, `assistant-fast`, `assistant-embedding`.

Создайте пользователя с бюджетом и его виртуальный ключ:

```bash
uv run python -m assistant.harness.gateway user create --user alice --budget 1 --period 30d
uv run python -m assistant.harness.gateway key create --alias alice-cli --user alice \
    --budget 0.5 --period 30d --models assistant-default,assistant-fast,assistant-embedding
```

Последняя строка вывода — ключ `sk-...`; он показывается один раз. Запишите его в `.env` как `ASSISTANT_LLM_API_KEY`, затем перезагрузите переменные и проверьте бюджет ключа:

```bash
set -a && source .env && set +a
uv run python -m assistant.harness.gateway key info
```

## 4. Проверка агента с памятью

Сценарий из двух «каналов»: в Telegram-диалоге пользователь сообщает факты, в CLI-диалоге агент их вспоминает.

```bash
uv run python - <<'EOF'
import asyncio, uuid
from assistant.core import AgentRequest
from assistant.harness.agent import run_agent
from assistant.harness.gateway import (EmbeddingsConfig, GatewayConfig, GatewayEmbeddingsClient,
    UsageLedger, configure_json_logging)
from assistant.harness.memory import (LongTermMemory, MemoryDatabase, MemoryDatabaseConfig,
    PostgresHistoryStore)

async def main():
    configure_json_logging()
    gw, ledger = GatewayConfig.from_env(), UsageLedger()
    async with MemoryDatabase(MemoryDatabaseConfig.from_env()) as db, \
            GatewayEmbeddingsClient(EmbeddingsConfig.from_env()) as emb:
        store, memory = PostgresHistoryStore(db), LongTermMemory(db, emb)
        async def ask(conv, text):
            r = await run_agent(AgentRequest(str(uuid.uuid4()), "alice", conv, text), store,
                                gateway_config=gw, long_term=memory, ledger=ledger)
            print(f"\n[{conv}] {text}\n→ {r.status}: {r.text or r.error}")
        await ask("telegram-1", "Запомни: я живу в Томске и люблю Python.")
        await ask("cli-1", "Где я живу и какой язык люблю?")
        print("\nПамять:", [i.content for i in await memory.list_recent("alice")])
        print("Токены:", ledger.snapshot())
asyncio.run(main())
EOF
```

Ожидается:

- в stderr — JSON-логи `llm.call` (модель, токены, латентность, `request_id`) без текста сообщений;
- в `telegram-1` модель вызывает `memory_save`;
- в `cli-1` агент отвечает про Томск и Python: факт найден в долговременной памяти;
- в выводе «Память» — сохранённый факт, в «Токены» — учёт по моделям.

Схема БД памяти создаётся автоматически при первом подключении.

## 5. Учёт расходов и бюджеты

Отчёт по моделям, пользователям и ключам (данные шлюза появляются с задержкой в несколько секунд):

```bash
uv run python -m assistant.harness.gateway spend --days 1
```

Проверка срабатывания бюджета: создайте ключ с крошечным бюджетом и сделайте с ним несколько запросов — после исчерпания шлюз отвечает ошибкой `budget_exceeded`.

```bash
uv run python -m assistant.harness.gateway key create --alias tiny --user bob --budget 0.0001 --models assistant-fast
```

## 6. Данные в БД памяти

```bash
docker exec -it assistant-memory-db psql -U assistant -d assistant \
    -c "select kind, content, embedding is not null as has_vector from memory_items;"
docker exec -it assistant-memory-db psql -U assistant -d assistant \
    -c "select conversation_id, revision, message_count from conversations;"
```

## 7. Автоматические проверки

```bash
uv run pytest -q
uv run ruff check .
uv run mypy
```

## Частые проблемы

| Симптом | Причина и решение |
| --- | --- |
| `required variable MEMORY_DB_PASSWORD is missing a value` | В `.env` нет переменных памяти — допишите их из `.env.example` |
| `Missing required gateway settings` / `Missing memory settings` | Переменные не загружены в терминал: `set -a && source .env && set +a` |
| `Embeddings: request was rejected (HTTP 501)` | Не скачана `nomic-embed-text`: `ollama pull nomic-embed-text` |
| `SchemaMismatchError` про размерность | Сменилась модель эмбеддингов; верните `ASSISTANT_EMBEDDING_DIMENSIONS` или пересоздайте БД памяти (`docker compose ... down -v` удалит все данные) |
| `gateway: unavailable` | LiteLLM ещё стартует или не запущен: `docker compose -f compose.gateway.yaml logs litellm` |
| `authentication_error` | В `ASSISTANT_LLM_API_KEY` неверный или заблокированный ключ |
