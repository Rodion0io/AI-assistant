# Подключение интерфейсов к шлюзу и памяти

Руководство для разработчиков каналов связи (Telegram-бот, CLI/TUI, веб и т. п.). Шлюз и память уже реализованы: [GATEWAY.md](GATEWAY.md), [MEMORY.md](MEMORY.md); запуск инфраструктуры — [RUNNING.md](RUNNING.md). Канал не обращается к моделям и БД напрямую: он формирует `AgentRequest` и вызывает сборку `run_agent` из `assistant/harness/agent.py`.

Для личного Telegram-бота привязка одного владельца задаётся в окружении. Сообщения обрабатываются последовательно в одном процессе, а история и compaction используют `PostgresHistoryStore`. Инструкция запуска — [TELEGRAM.md](TELEGRAM.md).

Локальный CLI при запуске с той же привязкой владельца открывает существующий диалог Telegram в PostgreSQL. Настройка описана в [руководстве CLI](LOCAL.md#продолжить-диалог-из-telegram).

## Что уже готово

| Компонент | Где | Что даёт каналу |
| --- | --- | --- |
| `run_agent` | `assistant/harness/agent.py` | Один вызов = один запуск агента: recall долговременной памяти, инструменты памяти, вызов модели через шлюз, сохранение истории |
| `PostgresHistoryStore` | `assistant/harness/memory/history.py` | Общая история диалогов всех каналов, compaction-summary, идемпотентность по `task_id` |
| `LongTermMemory` | `assistant/harness/memory/long_term.py` | Факты о пользователе, гибридный поиск, `list_recent` |
| `GatewayConfig`, `UsageLedger` | `assistant/harness/gateway/` | Подключение к LiteLLM Proxy и учёт токенов |

## Минимальный обработчик сообщения

Ресурсы (`MemoryDatabase`, клиент эмбеддингов) создаются один раз при старте канала и закрываются при остановке; `run_agent` вызывается на каждое сообщение.

```python
import uuid

from assistant.core import AgentRequest, AgentStatus, ContextConfig, HistoryStoreError
from assistant.harness.agent import run_agent


async def handle_message(user_id: str, conversation_id: str, text: str) -> str:
    request = AgentRequest(str(uuid.uuid4()), user_id, conversation_id, text)
    try:
        result = await run_agent(
            request,
            store,                      # PostgresHistoryStore, общий для канала
            gateway_config=gateway,     # GatewayConfig.from_env()
            long_term=memory,           # LongTermMemory; None — без долговременной памяти
            ledger=ledger,              # UsageLedger; необязателен
            context=ContextConfig(context_window_tokens=32768, response_tokens=1024),
        )
    except HistoryStoreError as exc:
        # Ответ мог не сохраниться. Не перезапускайте агент автоматически:
        # инструменты (например, memory_save) могли уже выполниться.
        return f"Не удалось сохранить диалог ({exc.error.code}). Повторите позже."
    if result.status is AgentStatus.COMPLETED:
        return result.text or ""
    return f"Ошибка: {result.error.code if result.error else 'unknown'}"
```

Полный рабочий пример с созданием ресурсов — раздел 4 [RUNNING.md](RUNNING.md).

## Обязательные правила для каналов

1. **Единый `user_id` во всех каналах.** Память и история адресуются по `user_id`. Telegram `chat_id`, логин CLI и т. п. — это идентификаторы канала, а не пользователя: канал должен отображать их на один внутренний `user_id` владельца. Иначе «начатое в Telegram» не будет видно в CLI. Таблица соответствия идентификаторов пока не реализована — её нужно согласовать и добавить.
2. **Новый `task_id` (UUID) на каждое сообщение.** Идемпотентен только повторный commit того же результата. Повторный запуск агента с тем же `task_id` даёт другой ответ модели и завершается `HistoryConflictError` (`history_conflict`), поэтому при ошибке канал не должен повторно отправлять сообщение с прежним `task_id`.
3. **Продолжение диалога из другого канала.** `conversation_id` выбирает канал. Чтобы продолжить существующий диалог, покажите пользователю `await store.list_conversations(user_id)` (возвращает `conversation_id`, число сообщений, заголовок и время обновления) и используйте выбранный `conversation_id`. Новый диалог — новый `conversation_id`.
4. **Один запуск на диалог одновременно.** `run_agent` со `PostgresHistoryStore` ставит запрос в очередь до чтения истории. После завершения запись получает итоговый статус. CAS истории остаётся дополнительной проверкой для записей в обход этого пути.
5. **Только шлюз.** Канал не вызывает провайдеров и Ollama напрямую; `GatewayConfig` отклоняет такие URL. Каждому каналу выдаётся собственный виртуальный ключ шлюза (`python -m assistant.harness.gateway key create --alias <user>-<channel> ...`, см. [GATEWAY.md](GATEWAY.md)), который кладётся в `ASSISTANT_LLM_API_KEY` этого канала. Master key каналам не передаётся.
6. **Без секретов в логах и коде.** Ключи и пароли — только из окружения (`.env` не коммитится).

## Общая очередь задач

Telegram и CLI с общей историей добавляют запросы в `dialogue_tasks` в PostgreSQL. Порядок задаётся при постановке запросов в очередь. Исполнитель канала ждёт своей очереди, затем использует собственные инструменты и возвращает ответ в тот же канал. Пара `user_id` и `conversation_id` определяет порядок; независимые диалоги могут выполняться одновременно. Команда `/queue` в обоих каналах показывает десять последних статусов этого диалога.

Очередь сохраняет идентификаторы, время и статусы. Для выполнения задачи должен оставаться запущенным принявший её процесс: именно он хранит запрос и разрешения канала. Отмена завершает задачу без повтора. При потере процесса следующая задача помечает оставшуюся запись как прерванную. Для ранее начатого выполнения действует пауза восстановления, покрывающая штатный лимит запуска Core. Повторное исполнение задач после перезапуска не предусмотрено.

## Что ещё не сделано

- **Общий каталог соответствий идентификаторов каналов и `user_id`** — см. правило 1.
- **Инструменты в сборке канала.** `run_agent` регистрирует инструменты памяти и переданные доверенной сборкой `tools`. [Локальный CLI](LOCAL.md) передаёт прикладные инструменты и связывает инструменты чтения файлов и `ShellExecutor` с конкретным запросом. Файловые изменения и MCP подключаются каналом по [INTEGRATION.md](../common/INTEGRATION.md).
