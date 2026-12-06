# Наблюдаемость ассистента

OpenTelemetry отправляет трассы в локальный Phoenix. LiteLLM сохраняет токены и стоимость в своей базе, а вкладка **Usage** показывает агрегированный расход. JSON-логи ассистента выводятся в stderr и содержат `trace_id` и `span_id`, когда трассировка включена. Логи и трассы приложения содержат технические поля и коды ошибок. Запись текста сообщений в трассах LiteLLM отключена.

## Запуск на Windows

Если в этом клоне `uv` лежит в `.tools/uv/bin`, добавьте его в `PATH` текущего окна PowerShell:

```powershell
$env:Path = "$(Resolve-Path .tools/uv/bin);$env:Path"
```

1. Выполните настройку бота и Ollama по [инструкции локального запуска](LOCAL_QWEN_WINDOWS.md). Вместо базовой команды запуска Compose добавьте файл наблюдаемости:

   ```powershell
   docker compose -p ai-assistant --env-file .env -f compose.gateway.yaml -f compose.observability.yaml up -d --wait --wait-timeout 180
   uv sync --locked
   ```

   Если используете OpenAI, добавьте `-f compose.gateway.openai.yaml` перед `-f compose.observability.yaml`.
2. Добавьте в `.env.telegram`:

   ```dotenv
   ASSISTANT_OTLP_ENDPOINT=http://127.0.0.1:6006/v1/traces
   ```

3. Перезапустите бот, если он уже опрашивает Telegram. Из корня проекта запустите:

   ```powershell
   uv run --locked --env-file .env.telegram python -m assistant.harness.telegram_bot
   ```

Phoenix доступен без входа с этой машины по адресу `127.0.0.1:6006`. Трассы сохраняются в томе `phoenix_data`. При остановке используйте те же файлы Compose с командой `stop`.

## Как посмотреть трассу

1. Отправьте боту обычный текстовый вопрос и дождитесь ответа.
2. Откройте [Phoenix](http://127.0.0.1:6006). Выберите проект **default** и откройте последнюю трассу `telegram.message`.
3. Разверните `agent.run`. В нём видны `history.load`, `llm.call` и `history.commit`. В `llm.call` есть модель, статус, токены и атрибут `litellm.call_id`. Вложенный `POST /v1/chat/completions` показывает обработку запроса в LiteLLM. В той же трассе видна отправка ответа `telegram.send`. При работе инструментов их события записываются на `agent.run` с исходным временем.
4. Скопируйте `litellm.call_id`, чтобы найти вызов в LiteLLM. Если открываете JSON-логи, найдите `llm.call` с тем же `trace_id`. При успешном ответе там также будет `request_id`. Экспорт трасс пакетный, поэтому запись может появиться с задержкой в несколько секунд.

## Как посмотреть строку расхода

1. Откройте [интерфейс LiteLLM](http://127.0.0.1:4000/ui). В стандартной локальной конфигурации логин — `admin`, пароль — локальный `LITELLM_MASTER_KEY` из `.env`.
2. Откройте **Usage** для агрегированного расхода по датам и моделям. Для отдельной строки откройте **Logs**, выберите период и вставьте `litellm.call_id` из Phoenix в поиск. Можно искать и по `request_id` из JSON-лога.
3. Проверьте входные и выходные токены, статус и `spend`. Стоимость локальной Qwen условная и рассчитана по тарифам из [конфигурации LiteLLM](../../config/litellm/config.yaml). Она не означает платёж провайдеру. Стоимость в LiteLLM считается на стороне шлюза один раз, даже когда в Phoenix видны несколько участков одного вызова.

Если интерфейс округляет маленькую сумму до `$0.00`, посмотрите точное значение `spend_usd` в терминале:

```powershell
uv run --locked --env-file .env python -m assistant.harness.gateway spend --days 1 --request-id '<litellm.call_id>'
```

Если строки ещё нет, подождите несколько секунд и повторите поиск. Если запрос сделан раньше, укажите больший диапазон в `--days`.

Для контрольной проверки отправьте `/history`. В Phoenix появится `telegram.history` с `history.count` и отправкой ответа. Команда не вызывает модель, поэтому новой строки расхода за неё не будет.
