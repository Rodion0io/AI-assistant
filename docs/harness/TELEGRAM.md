# Личный Telegram-бот

Бот работает в одном процессе, опрашивает Telegram и принимает текст только в личном чате указанного владельца. Он использует LiteLLM, сохраняет историю в PostgreSQL и включает compaction с окном 32 768 токенов. Схема развёртывания рассчитана на один процесс бота на токен. При общей привязке владельца запросы Telegram и CLI обрабатываются в одной очереди. `/queue` показывает последние статусы диалога.

Бот отображает Markdown в ответах ассистента, включая заголовки, списки, выделение и блоки кода. Ответы со вставками HTML или Markdown-медиа и ответы, для которых Telegram отклонил форматирование, отправляются обычным текстом.

«Запомни: я люблю мороженое и автомобили» сохраняет фразу целиком в долговременной памяти. «Что я люблю?» показывает сохранённые предпочтения. Эти команды доступны в Telegram и в CLI с общей историей.

Если параллельный запуск записал новые сообщения во время генерации, бот один раз перечитывает историю и заново формирует ответ с учётом этих сообщений.

Точный сценарий, проверенный на Windows с portable Ollama и Qwen 1.7B, описан в [инструкции локального запуска](LOCAL_QWEN_WINDOWS.md).

## Запуск с чистого клона

1. В корне клона проверьте, что Docker запущен, и подготовьте Python. Проект использует Docker Compose v2, Python 3.12 и uv версии из [pyproject.toml](../../pyproject.toml).

   ```powershell
   docker info --format '{{.OSType}}'
   uv --version
   uv python install 3.12
   uv sync --locked
   ```

   Docker должен вывести `linux`, а `uv --version` — `0.13.12`, как в текущем проекте. Выберите эту версию при установке по [официальной инструкции](https://docs.astral.sh/uv/getting-started/installation/).

2. Создайте локальные файлы настроек из шаблонов. Это команды PowerShell, в Bash вместо `Copy-Item` используйте `cp`. Если локальные файлы уже существуют, откройте их для редактирования.

   ```powershell
   Copy-Item .env.example .env
   Copy-Item .env.telegram.example .env.telegram
   ```

   В `.env` задайте три разных случайных значения для `LITELLM_DB_PASSWORD`, `MEMORY_DB_PASSWORD` и `LITELLM_MASTER_KEY`. Для генерации каждого значения можно запустить `uv run --locked python -c "import secrets; print(secrets.token_hex(24))"`. К мастер-ключу добавьте префикс `sk-`. В `ASSISTANT_MEMORY_DATABASE_URL` замените пароль в строке подключения на значение `MEMORY_DB_PASSWORD`. Оба файла с настройками исключены из Git.

3. **Выберите режим шлюза.** Для GPT запишите свой ключ в `OPENAI_API_KEY` файла `.env`. На стороне OpenAI должна быть доступна квота API в организации, выпустившей ключ. Запустите Compose с двумя файлами. Docker скачает образы LiteLLM и PostgreSQL. [Ключ OpenAI API](https://platform.openai.com/api-keys) · [Биллинг API](https://platform.openai.com/settings/organization/billing/overview)

   ```powershell
   docker compose -p ai-assistant --env-file .env -f compose.gateway.yaml -f compose.gateway.openai.yaml up -d --wait --wait-timeout 180
   ```

   Если выбрали локальную Qwen, запустите Ollama на компьютере, скачайте модели и используйте базовый Compose. Для этого режима нужен доступ из контейнера LiteLLM к Ollama. Значение по умолчанию для Docker Desktop — `http://host.docker.internal:11434`.

   ```powershell
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ollama pull qwen3:1.7b
   docker compose -p ai-assistant --env-file .env -f compose.gateway.yaml up -d --wait --wait-timeout 180
   ```

4. **Выпустите ключ бота.** Проверьте, что шлюз отвечает `gateway: alive` и в списке моделей есть `assistant-default`. Ключ для бота напечатается в последней строке команды `key create`. Выпускать его заново при каждом перезапуске не нужно.

   ```powershell
   uv run --locked --env-file .env python -m assistant.harness.gateway health
   uv run --locked --env-file .env python -m assistant.harness.gateway models
   uv run --locked --env-file .env python -m assistant.harness.gateway key create --alias owner-telegram --budget 0.5 --period 30d --models assistant-default
   ```

   В `.env.telegram` запишите полученный ключ в `ASSISTANT_LLM_API_KEY` и перенесите `ASSISTANT_MEMORY_DATABASE_URL` из `.env`. Для GPT укажите `ASSISTANT_LLM_OUTPUT_LIMIT_FIELD=max_completion_tokens`. Для Qwen оставьте `max_tokens`. Если загрузка локальной модели при первом запросе занимает больше 30 секунд, укажите, например, `ASSISTANT_LLM_TIMEOUT_S=90`. Ключ OpenAI и мастер-ключ LiteLLM остаются в `.env`.

5. **Привяжите Telegram.** Создайте бота командой `/newbot` в официальном [@BotFather](https://t.me/BotFather). Запишите токен в `ASSISTANT_TELEGRAM_BOT_TOKEN` файла `.env.telegram`, а числовой ID человека, который будет писать боту, — в `ASSISTANT_TELEGRAM_USER_ID`. Владелец чата может отличаться от человека, на чьём компьютере работает бот. Если переносите существующего бота, передайте токен отдельно по защищённому каналу и остановите его процесс на прежнем компьютере перед запуском. Если разворачиваете ассистента с новой БД, `ASSISTANT_USER_ID=owner` можно оставить. [Инструкция Telegram](https://core.telegram.org/bots/tutorial)

   Если числовой ID неизвестен, до запуска бота выполните следующий блок PowerShell. Отправьте одноразовый код своему боту в личном чате и нажмите Enter в PowerShell. Команда выведет ID отправителя этого сообщения. [Telegram Bot API getUpdates](https://core.telegram.org/bots/api#getupdates)

   ```powershell
   $tokenLine = Get-Content -LiteralPath .env.telegram |
       Where-Object { $_ -like 'ASSISTANT_TELEGRAM_BOT_TOKEN=*' } |
       Select-Object -First 1
   $telegramToken = ($tokenLine -split '=', 2)[1].Trim()
   $telegramProbe = 'id-' + [guid]::NewGuid().ToString('N')
   Write-Host "Отправьте боту сообщение: $telegramProbe"
   [void](Read-Host 'После отправки нажмите Enter')
   try {
       $updates = Invoke-RestMethod -Uri "https://api.telegram.org/bot${telegramToken}/getUpdates" -ErrorAction Stop
       $updates.result |
           Where-Object { $_.message.chat.type -eq 'private' -and $_.message.text -ceq $telegramProbe } |
           Select-Object -Last 1 |
           ForEach-Object { $_.message.from.id }
   } catch {
       Write-Warning 'Не удалось получить ID. Проверьте токен и остановите другие процессы бота.'
   } finally {
       Remove-Variable tokenLine,telegramToken
   }
   ```

6. **Запустите бота.** Откройте его личный чат и отправьте `/start`, затем обычное сообщение. Чтобы проверить историю, сообщите короткий факт, перезапустите бота и спросите о нём в том же чате.

   ```powershell
   uv run --locked --env-file .env.telegram python -m assistant.harness.telegram_bot
   ```

   Команда `/history` показывает число сохранённых сообщений текущего диалога. Она читает счётчик из PostgreSQL и не добавляет в историю ни команду, ни ответ на неё. Обычный обмен из одного сообщения пользователя и одного ответа добавляет две записи.

   Остановка — Ctrl+C. Если GPT возвращает `429 insufficient_quota`, проверьте баланс и лимит организации OpenAI, выпустившей ключ. Ответ `gateway: alive` подтверждает доступность LiteLLM. Первый ответ в Telegram проверяет цепочку целиком.

В Git входят код, Compose, конфигурации моделей, шаблоны `.env.example` и `.env.telegram.example` и файлы зависимостей. Настройки с реальными ключами, виртуальное окружение и тома Docker остаются на машине. Чистый клон начинает с пустой истории.

Для адресной проверки обработчиков без Telegram, LiteLLM и PostgreSQL используйте `uv run --locked pytest -q tests/test_telegram_bot.py`.

## Поиск в интернете

Укажите `SEARXNG_BASE_URL` или `BRAVE_SEARCH_API_KEY` в `.env.telegram` и перезапустите бота. Для локального SearXNG с включённым форматом JSON используйте `SEARXNG_BASE_URL=http://127.0.0.1:8080`. Отправьте «Найди в интернете официальный сайт TSU.InTime и дай ссылку». Строка «🌐 Поиск выполнен» подтверждает успешный вызов поиска.

Для занятий отправьте «Покажи расписание группы 972303 на 7 декабря 2026». Бот запрашивает расписание напрямую в TSU.InTime по номеру группы и дате. Время занятий указано по Томску.

## Google Календарь

Включите **Google Calendar API** в Google Cloud, скачайте JSON клиента типа **Desktop app** и держите его вне репозитория. В режиме **External → Testing** добавьте свой Google-аккаунт в **Test users**. [Настройка Google OAuth](https://developers.google.com/workspace/calendar/api/quickstart/python)

Из корня проекта запустите авторизацию с путём к JSON или папке, где лежит один файл `client_secret_*.json`.

```powershell
uv run --locked python -m assistant.capabilities.google_calendar_auth --credentials 'C:\path\to\client_secret.json'
uv run --locked python -m assistant.capabilities.google_calendar
```

Выберите аккаунт в открывшемся браузере и подтвердите доступ. Бот использует сохранённое на компьютере подключение после запуска или перезапуска. Для запуска под другим системным пользователем авторизуйтесь под той же учётной записью, под которой будет работать бот.

Попросите бота «Что у меня в календаре завтра?» или «Добавь встречу завтра с 14:00 до 15:00». Он читает основной календарь, а перед добавлением показывает название и время события для проверки. Отправьте `/calendar_confirm` с кодом из предпросмотра, чтобы записать событие, или `/calendar_cancel`, чтобы отменить. По умолчанию относительные даты рассчитываются в часовом поясе `Asia/Tomsk`. Часовой пояс можно задать в `ASSISTANT_TIME_ZONE`.
