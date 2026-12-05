# Локальный запуск Telegram-бота с Qwen на Windows

Этот вариант использовали при проверке проекта. Portable Ollama работает на Windows, LiteLLM и PostgreSQL работают в Docker Desktop, а Telegram-бот запускается из Python-окружения проекта. Модель — **Qwen 1.7B**, в LiteLLM она называется `assistant-fast`. Для генерации ответов используется локальная модель, поэтому ключ OpenAI не нужен. Когда бот остановлен или компьютер выключен, Telegram не получает ответы.

## 1. Подготовьте проект

Откройте Docker Desktop в режиме Linux-контейнеров. Установите [uv](https://docs.astral.sh/uv/getting-started/installation/) версии 0.13.12. Выполняйте команды PowerShell из корня клона.

```powershell
docker info --format '{{.OSType}}'
uv python install 3.12
uv sync --locked
```

Для первого запуска создайте локальные файлы настроек. Если они уже существуют, откройте их для редактирования.

```powershell
Copy-Item .env.example .env
Copy-Item .env.telegram.example .env.telegram
```

В `.env` задайте три разных случайных значения для `LITELLM_DB_PASSWORD`, `MEMORY_DB_PASSWORD` и `LITELLM_MASTER_KEY`. Для каждого значения можно использовать `uv run --locked python -c "import secrets; print(secrets.token_hex(24))"`. К мастер-ключу добавьте префикс `sk-`. В `ASSISTANT_MEMORY_DATABASE_URL` подставьте пароль из `MEMORY_DB_PASSWORD`. Укажите адрес, по которому LiteLLM из Docker Desktop подключится к Ollama на Windows:

```dotenv
OLLAMA_API_BASE=http://host.docker.internal:11434
```

## 2. Скачайте и запустите portable Ollama

В рабочем запуске использовался распакованный архив Ollama 0.40.21 для Windows x64. Артефакты и контрольная сумма опубликованы в [релизе Ollama](https://github.com/ollama/ollama/releases/expanded_assets/v0.40.21). Архив и модели скачиваются при первом запуске. Они занимают несколько гигабайт.

```powershell
New-Item -ItemType Directory -Force .tools | Out-Null
$archive = '.tools/ollama-windows-amd64-0.40.21.zip'
curl.exe --fail --location --retry 4 --continue-at - --output $archive https://github.com/ollama/ollama/releases/download/v0.40.21/ollama-windows-amd64.zip
if ($LASTEXITCODE -ne 0) { throw 'Не удалось скачать архив Ollama.' }
$expectedHash = 'fa72024c5efea1161a595d09838e045f2a100feb8ab0c01f4d5b3c9d92c64130'
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'Контрольная сумма архива Ollama не совпала.'
}
Expand-Archive -LiteralPath $archive -DestinationPath .tools/ollama-0.40.21
```

Запустите Ollama в отдельном окне PowerShell из корня проекта и оставьте окно открытым. Настройки ниже держат модель на локальном порту и сохраняют веса внутри папки проекта.

```powershell
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_MODELS = Join-Path (Get-Location) '.tools/ollama-models'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_NO_CLOUD = '1'
& ./.tools/ollama-0.40.21/ollama.exe serve
```

Вернитесь в основное окно PowerShell и скачайте лёгкую модель, которую использует бот. Ollama выбирает доступное оборудование автоматически. В проверенном запуске использовалась NVIDIA RTX 3060.

```powershell
& ./.tools/ollama-0.40.21/ollama.exe pull qwen3:1.7b
& ./.tools/ollama-0.40.21/ollama.exe list
```

## 3. Поднимите LiteLLM и PostgreSQL

Для локальной модели используется базовый файл Compose. Проверьте шлюз и выпустите виртуальный ключ бота с доступом к `assistant-fast`. Ключ печатается в последней строке. Его можно переиспользовать после перезапуска, пока сохраняется том базы LiteLLM.

```powershell
docker compose -p ai-assistant --env-file .env -f compose.gateway.yaml up -d --wait --wait-timeout 180
uv run --locked --env-file .env python -m assistant.harness.gateway health
uv run --locked --env-file .env python -m assistant.harness.gateway key create --alias owner-telegram-local --budget 0.5 --period 30d --models assistant-fast
```

Значение бюджета относится к виртуальному ключу LiteLLM. Стоимость локальной модели в конфигурации условная.

## 4. Настройте и запустите Telegram-бота

Создайте бота у [@BotFather](https://t.me/BotFather) или получите токен уже созданного бота. Укажите в `.env.telegram` токен и числовой ID человека, который будет писать боту. Способ узнать ID описан в [общей инструкции Telegram](TELEGRAM.md#запуск-с-чистого-клона). Один токен использует один запущенный процесс бота.

| Поле в `.env.telegram` | Значение |
| --- | --- |
| `ASSISTANT_TELEGRAM_BOT_TOKEN` | Токен от BotFather |
| `ASSISTANT_TELEGRAM_USER_ID` | Числовой ID владельца чата |
| `ASSISTANT_USER_ID` | `owner` для новой базы |
| `ASSISTANT_LLM_ENDPOINT` | `http://127.0.0.1:4000/v1/chat/completions` |
| `ASSISTANT_LLM_MODEL` | `assistant-fast` |
| `ASSISTANT_LLM_API_KEY` | Виртуальный ключ из шага 3 |
| `ASSISTANT_LLM_OUTPUT_LIMIT_FIELD` | `max_tokens` |
| `ASSISTANT_LLM_TIMEOUT_S` | `90`, чтобы дождаться холодной загрузки модели |
| `ASSISTANT_MEMORY_DATABASE_URL` | Строка подключения из `.env` |

```powershell
uv run --locked --env-file .env.telegram python -m assistant.harness.telegram_bot
```

После сообщения «Telegram-бот запущен» отправьте ему `/start`, затем обычный вопрос. Для проверки истории вызовите `/history` до и после успешного обмена. Количество сообщений должно вырасти на 2. Два вызова `/history` подряд возвращают одно и то же число.

При повторном запуске достаточно открыть Docker Desktop, запустить `ollama serve` с теми же переменными, поднять Compose и запустить бота. Чтобы остановить бот или Ollama, нажмите Ctrl+C в соответствующем окне. Чтобы остановить контейнеры с сохранением данных, выполните:

```powershell
docker compose -p ai-assistant --env-file .env -f compose.gateway.yaml stop
```

## Что передать через Git

- Код бота и сборки Harness, тесты, инструкции, файлы Compose и конфигурацию LiteLLM.
- `pyproject.toml`, `uv.lock`, `.gitignore` и шаблоны `.env.example` и `.env.telegram.example`.

Файлы `.env` и `.env.telegram`, скачанный архив, Ollama и веса модели в `.tools/`, виртуальное окружение и тома Docker остаются на машине. История чата и виртуальные ключи хранятся в PostgreSQL. Коллега с чистым клоном создаёт свои файлы настроек и выпускает свой виртуальный ключ.
