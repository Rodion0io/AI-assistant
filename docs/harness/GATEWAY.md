# LLM-шлюз (Harness)

Сквозные трассы, дашборд и поиск отдельной строки расхода описаны в [инструкции по наблюдаемости](OBSERVABILITY.md).

Пошаговый запуск и проверка: [RUNNING.md](RUNNING.md).

Единая точка всех вызовов моделей — **LiteLLM Proxy** ([config.yaml](../../config/litellm/config.yaml), [compose.gateway.yaml](../../compose.gateway.yaml)). Python-часть — пакет [assistant/harness/gateway](../../assistant/harness/gateway).

## Как требования закрыты

| Требование | Реализация |
| --- | --- |
| Единая точка вызовов | Чат, compaction и эмбеддинги идут только на `LiteLLM /v1/*`. Приложение знает лишь алиасы `assistant-default`, `assistant-fast`, `assistant-embedding`; провайдеры и их ключи — только в конфиге шлюза |
| Запрет прямых вызовов | `GatewayConfig`, `EmbeddingsConfig`, `GatewayAdminConfig` отклоняют URL провайдеров (OpenAI, Anthropic, Google, Mistral, OpenRouter, Ollama `:11434` и др.). |
| Учёт токенов | Авторитетно — spend logs LiteLLM в PostgreSQL (токены и стоимость каждого запроса, без текстов промптов). Дополнительно `MeteredLLMClient` + `UsageLedger` считают токены по моделям в процессе |
| Бюджеты | Глобальный бюджет прокси; бюджеты пользователей (`/user/new`) и виртуальных ключей (`/key/generate`) с периодом сброса, allowlist моделей, RPM/TPM, параллелизм. Значения по умолчанию и верхние границы ключей — в `default_key_generate_params` / `upperbound_key_generate_params`. Превышение → ошибка шлюза, Core нормализует её в `budget_exceeded` |
| Маршрутизация | Router LiteLLM: группы моделей, балансировка `simple-shuffle` между deployment-ами группы, cooldown упавших, `fallbacks` (default → fast) и `context_window_fallbacks` (fast → default), повтор 1 раз, таймауты |
| Логирование | Шлюз: `json_logs: true` + spend logs. Приложение: одна JSON-запись `llm.call` на вызов (модель, статус, латентность, токены, `request_id` шлюза, `task_id`, код ошибки) без содержимого сообщений |

Стоимость локальных моделей Ollama в конфиге условная (как у небольшой облачной модели) — иначе spend всегда 0 и бюджеты не проверить.

Для локальной `assistant-fast` (Qwen 1.7B) шлюз отключает внутренние рассуждения, чтобы они не занимали лимит токенов ответа.

## Компоненты

- `create_llm_client` / `create_metered_llm_client` — клиент Core, направленный только на шлюз; metered-вариант добавляет логи и учёт (реализует `TokenLimitedLLMClient`, поэтому работает и с compaction).
- `GatewayEmbeddingsClient` — `/v1/embeddings` через шлюз: батчи, проверка размерности и порядка, безопасные ошибки (`budget_exceeded`, `rate_limit`, …).
- `GatewayAdminClient` — пользователи, виртуальные ключи, бюджеты, блокировка, список моделей, health. Использует master key; агенту и каналам он не передаётся — им выдаются виртуальные ключи.
- `SpendLogsClient`, `fetch_all_logs`, `summarize_spend` — данные для дашборда расходов (по моделям, пользователям, ключам).

## Запуск и администрирование

```bash
cp .env.example .env   # заполните пароли и ключи
docker compose -f compose.gateway.yaml --env-file .env up -d
ollama pull nomic-embed-text   # модель эмбеддингов для памяти
set -a; source .env; set +a

uv run python -m assistant.harness.gateway health
uv run python -m assistant.harness.gateway models
uv run python -m assistant.harness.gateway user create --user alice --budget 5 --period 30d
uv run python -m assistant.harness.gateway key create --alias alice-telegram --user alice \
    --budget 2 --period 30d --models assistant-default,assistant-fast,assistant-embedding --rpm 60
uv run python -m assistant.harness.gateway key info      # ключ берётся из ASSISTANT_LLM_API_KEY
uv run python -m assistant.harness.gateway spend --days 7
```

Ключи никогда не передаются аргументами командной строки. Сгенерированный ключ показывается один раз — положите его в `ASSISTANT_LLM_API_KEY` соответствующего канала.

## Проверено

- Вживую на LiteLLM v1.112.2 + Ollama (qwen3): admin CLI, создание пользователя и ключа, tool calling агента через шлюз, превышение бюджета ключа (третий запрос отклонён `budget_exceeded`), отчёт `spend`. Эмбеддинги вживую не проверены: нужна `nomic-embed-text` (генеративные qwen3 в Ollama эмбеддинги не отдают).
