# AI Assistant

Командный проект персонального ИИ-ассистента на Python 3.12. Исходные требования преподавателя: [ASSIGNMENT.md](docs/common/ASSIGNMENT.md). Технические решения команды описаны отдельно в [OVERVIEW.md](docs/common/OVERVIEW.md), [архитектуре](docs/common/ARCHITECTURE.md) и [TECH_STACK.md](docs/common/TECH_STACK.md).

## Компоненты и архитектура

- **Core** — собственный Agent Loop и native tool calling, клиент LLM-шлюза, инструменты, загрузчики инструкций, MCP tools-клиент, управление контекстом и compaction.
- **Harness** — шлюз, постоянное хранение, очередь, пользовательские каналы, изолированные исполнители и наблюдаемость. Доступны [LLM-шлюз](docs/harness/GATEWAY.md), [память](docs/harness/MEMORY.md), [личный Telegram-бот](docs/harness/TELEGRAM.md) и [Docker-песочница локального CLI](docs/harness/LOCAL.md). Запуск инфраструктуры описан в [RUNNING.md](docs/harness/RUNNING.md), подключение интерфейсов — в [CHANNELS.md](docs/harness/CHANNELS.md).
- **Capabilities** — веб-поиск, системные напоминания, личный календарь Google и расписание ТГУ. Локальная настройка описана в [LOCAL.md](docs/harness/LOCAL.md).

Поток работы: канал → очередь/worker Harness → Core → LLM-шлюз → инструменты → ответ и атомарное сохранение. Core не импортирует конкретные Harness/Capabilities; зависимости связывает доверенная сборка. Команды агента выполняются только изолированным исполнителем Harness, без fallback на хост.

## Структура

```text
assistant/
├── core/                 # Реализованное ядро
├── harness/
│   ├── gateway/          # LiteLLM: клиенты, эмбеддинги, ключи/бюджеты, учёт, admin CLI
│   ├── memory/           # История диалогов и долговременная память (PostgreSQL + pgvector)
│   ├── agent.py          # Сборка: Core + шлюз + память + инструменты
│   ├── local.py          # Локальный CLI с прикладными инструментами
│   ├── runtime.py        # Подготовка Docker и локального шлюза
│   ├── sandbox.py        # Контейнерное исполнение shell
│   ├── telegram_bot.py   # Личный чат с ассистентом в Telegram
│   └── workspace.py      # Чтение файлов выбранной рабочей папки
├── capabilities/        # Прикладные инструменты
└── dev_cli.py            # Временный CLI: диалог и demo_echo
tests/                  # Автоматические offline-тесты и явные тестовые адаптеры
docs/common/            # Задание, архитектура, контракты, руководство интеграции
docs/core/              # Спецификации подсистем Core
docs/harness/           # Шлюз и память
AGENTS.md               # Правила разработки репозитория
pyproject.toml          # Python 3.12, зависимости и проверки
uv.lock                 # Зафиксированные версии
```

## Окружение и установка

Нужны Git, Python 3.12 и uv версии, указанной в pyproject.toml. Core использует asyncio, dataclasses и Protocol; runtime-библиотеки — httpx, jsonschema, PyYAML, tiktoken и официальный MCP Python SDK. Agent Loop и compaction не делегируются агентному фреймворку. Допустимость вспомогательных библиотек преподавателем пока не подтверждена.

```bash
uv python install 3.12
uv sync --locked
```

Docker/Docker Compose, LiteLLM Proxy, PostgreSQL/pgvector и стек наблюдаемости относятся к целевой инфраструктуре Harness. Для offline-тестов они не нужны.

## Telegram-бот

Для повторения проверенного локального запуска используйте [инструкцию для Windows с Qwen 1.7B](docs/harness/LOCAL_QWEN_WINDOWS.md).

Бот принимает текст из личного чата владельца, отправляет запросы через LiteLLM и хранит историю в PostgreSQL. Для запуска понадобятся токен от BotFather, числовой Telegram ID владельца и виртуальный ключ шлюза. См. [пошаговую настройку для PowerShell](docs/harness/TELEGRAM.md).

## Локальный CLI AI Assistant

После первичной настройки CLI запускается одной командой. Он подготавливает песочницу, при необходимости поднимает настроенный локальный LiteLLM и читает файлы из выбранной рабочей папки.

```powershell
uv run --locked --env-file .env python -m assistant.harness.local
```

Первичная настройка, запуск с `--workspace` и сценарии защиты описаны в [инструкции запуска](docs/harness/LOCAL.md).

## Development CLI

Требуется уже работающий LLM-шлюз. Прямые обращения к провайдерам вместо шлюза запрещены.

```bash
export ASSISTANT_LLM_ENDPOINT="http://127.0.0.1:4000/v1/chat/completions"
export ASSISTANT_LLM_MODEL="<configured-gateway-model>"
uv run python -m assistant.dev_cli
```

При необходимости передайте ASSISTANT_LLM_API_KEY из безопасного окружения. Не сохраняйте ключ в репозитории. `.env` автоматически не читается. `/exit`, `/quit` или EOF завершают сеанс; Ctrl+C отменяет запрос и выходит.

CLI поддерживает временную историю одной сессии и demo_echo. Файловые/shell-инструменты, инструкции, MCP и compaction в его сборку не подключены. Подробности: [Development CLI](docs/common/DEVELOPMENT_CLI.md).

## Проверки

Локальные трассы и расход можно посмотреть по [инструкции для Phoenix и LiteLLM](docs/harness/OBSERVABILITY.md).

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv lock --check --offline
git diff --check
```

Правила адресного тестирования для ИИ-разработчиков — в [AGENTS.md](AGENTS.md). Тесты не требуют реальных внешних сервисов; их успешность не подтверждает изоляцию или транзакции ещё не созданного Harness.

## Передача команде

Публичные контракты Core v0.1 — стабильная основа командной разработки. Несовместимые изменения требуют согласования владельца Core и разработчиков зависимых компонентов. Точный API — [contracts.py](assistant/core/contracts.py) и [CONTRACTS.md](docs/common/CONTRACTS.md).

Начните с [INTEGRATION.md](docs/common/INTEGRATION.md), затем изучите [архитектуру Core](docs/core/ARCHITECTURE.md). Подсистемы проверены локально с тестовыми зависимостями; реальные шлюз/модели, MCP-серверы, файловые ACL/CAS и ОС требуют интеграционной проверки. Получение баллов и полнота демонстрации лабораторной этим статусом не утверждаются.

Правила командной работы: [CONTRIBUTING.md](docs/common/CONTRIBUTING.md).
