# Интеграция Core с Harness и Capabilities

Статус: руководство для стабильного публичного API Core v0.1. Формальные сигнатуры и семантика — в [CONTRACTS.md](CONTRACTS.md) и [contracts.py](../../assistant/core/contracts.py). [ASSIGNMENT.md](ASSIGNMENT.md) содержит требования преподавателя; этот документ содержит технические решения команды. Внутреннее устройство БД, очереди и прикладных интеграций определяют их владельцы.

## Harness: минимальная сборка

Обязательные зависимости CoreAgent: AgentConfig, LLMClient и HistoryStore. Необязательные: ToolRegistry, EventSink, AgentsLoader, SkillsCatalog и TokenCounter. Конкретный CoreAgent импортируется из assistant.core.agent; общие модели/Protocol — из assistant.core.

Ниже — функция сборки, не production-хранилище. Caller предоставляет авторизованный запрос и HistoryStore, держит исключительное выполнение диалога и выбирает шлюз:

```python
from assistant.core import AgentConfig, AgentRequest, AgentResult, HistoryStore
from assistant.core.agent import CoreAgent
from assistant.core.llm import ChatCompletionsClient


async def run_text(
    request: AgentRequest,
    history: HistoryStore,
    *,
    endpoint: str,
    model: str,
    api_key: str | None,
) -> AgentResult:
    async with ChatCompletionsClient(endpoint=endpoint, api_key=api_key) as client:
        agent = CoreAgent(
            config=AgentConfig(model=model, instructions="You are a personal assistant."),
            llm_client=client,
            history_store=history,
        )
        return await agent.run(request)
```

По умолчанию реестр пуст и нет разрешённых инструментов. max_iterations=20; рабочий deadline и отдельный final_save_timeout_s конфигурируются. Ошибка сохранения поднимает HistoryStoreError; внешняя отмена распространяется как CancelledError. Обрабатывать их и устанавливать итоговый статус задачи должен worker Harness. Не перезапускайте весь агент из-за неизвестного исхода commit: инструменты могли уже исполниться.

### LLM Gateway и ресурсы клиента

Все модельные запросы, включая compaction, идут через согласованный gateway endpoint. Harness развёртывает LiteLLM Proxy/аналог и задаёт модель, аутентификацию, бюджеты и маршрутизацию. Core не проверяет физическую принадлежность доверенного URL шлюзу. Не используйте endpoint провайдера вместо шлюза.

ChatCompletionsClient владеет HTTP-пулом; async with или aclose обязательны. Общий клиент можно переиспользовать, если закрытие происходит после всех активных запросов. Поле output_limit_field выбирается доверенной конфигурацией: max_completion_tokens или max_tokens. Автоматического переключения поля и повторов нет. Подробнее — [LLM Client](../core/ARCHITECTURE.md#10-собственный-llm-http-client).

### История и summary

HistoryStore предоставляет load_history и commit_run. Адресация — user_id/conversation_id; task_id глобально уникален. Harness авторизует владельца, возвращает отделённую связную историю и атомарно добавляет исходную дельту сообщений вместе с результатом. Одинаковый commit повторно успешен, изменившийся payload при том же task_id — конфликт.

Токенный режим требует CompactingHistoryStore: прежние методы плюс load_context_snapshot и commit_compacted_run. Нужен атомарный снимок исходной истории, ревизии и отдельного summary. CAS ревизии, append истории, результат и summary публикуются одной транзакцией. None в summary_update сохраняет прежний summary. Первичная история не удаляется.

При повторном commit сначала проверяется task_id и идентичность всего payload, и только для нового task_id — expected_revision. Идентичный уже сохранённый payload должен быть успешен даже после смены ревизии из-за первого commit. Оба API разделяют пространство task_id; legacy commit также меняет ревизию и сохраняет summary. Проверка владельца, диапазона и детерминированного checksum обязательна. Подробный алгоритм и обязательства: [Context Management](../core/CONTEXT_MANAGEMENT.md#обязательства-разработчика-harness).

Долговременную память и векторный поиск реализует Harness. Их можно предоставлять через согласованные Tool; не подменяйте оригинальные сообщения истории результатами поиска, нарушая диапазоны/checksum summary. Схему БД и алгоритм поиска это руководство не задаёт.

### Workspace и разрешения

Для каждого запуска создайте новый WorkspaceExecutor с неизменным WorkspaceBinding(task_id, user_id, conversation_id). Корневой физический путь остаётся внутри Harness. На том же исполнителе создаются файловые инструменты, AgentsLoader и SkillsCatalog. Не переиспользуйте bound-инструменты и каталоги навыков между запусками; проверка ID в Core не доказывает правильность физического mount.

WorkspaceExecutor предоставляет binding, read_file и list_directory. Harness обеспечивает ACL, изоляцию, лимиты реального I/O и защиту от обхода через ссылки/гонки. WritableWorkspaceExecutor дополнительно реализует read_file_snapshot, write_file и edit_file. Создание не перезаписывает существующий файл; замена требует актуальной ревизии. Проверка ревизии, единственного текстового совпадения и публикация — одна атомарная операция с ограничением UTF-8 размера. Не реализуйте edit незащищённой парой read/write.

Пример подключения файловых инструментов к исполнителю текущего запроса:

```python
from assistant.core import AgentRequest, WorkspaceBinding, WorkspaceExecutor
from assistant.core.instructions import AgentsLoader
from assistant.core.tools import ReadFileTool, ToolRegistry


def workspace_tools(
    request: AgentRequest, executor: WorkspaceExecutor
) -> tuple[ToolRegistry, AgentsLoader]:
    expected = WorkspaceBinding(request.task_id, request.user_id, request.conversation_id)
    if executor.binding != expected:
        raise ValueError("Workspace belongs to another run")
    registry = ToolRegistry()
    registry.register(ReadFileTool(executor))
    return registry, AgentsLoader(executor)
```

Передайте registry и loader в CoreAgent и добавьте read_file в AgentConfig.allowed_tool_names. Для SkillsCatalog зарегистрируйте LoadSkillTool с тем же каталогом и передайте skills_catalog в CoreAgent; разрешите load_skill явно. Смотрите [AGENTS.md loader](../core/AGENTS_LOADER.md), [Skills loader](../core/SKILLS_LOADER.md) и [файловые изменения](../core/FILE_MUTATIONS_PROPOSAL.md).

Allowlist задаёт доступность инструмента, но не заменяет доверенную авторизацию внешних изменений. Для write_file/edit_file нужен WorkspaceWritePermission на точные канонические пути текущего binding. Модель, AGENTS.md и SKILL.md не могут создавать разрешения. Исполнитель повторно проверяет реальные права независимо от Core.

### Shell и stdio MCP

ShellExecutor предоставляет binding, available_shells и execute(request, permission=...). Регистрируется ExecuteShellTool с отдельным ShellPermission и allowlist. available_shells содержит только реально проверенные адаптеры; pwsh означает PowerShell 7+. Cwd не ограничивает остальные пути команды. Без вложенного WorkspaceWritePermission workspace read-only. Реальные ACL, default-denied сеть, квоты и остановка/reap всех потомков при отмене — обязанности Harness. Если обеспечить изоляцию невозможно, откажите до запуска; host fallback запрещён. См. [Shell Tools](../core/SHELL_TOOLS.md).

Для MCP Streamable HTTP готовый Core MCPClient получает доверенные серверы, политики и ключи. Для stdio требуется IsolatedMCPTransport, реализующий binding и open(config) → SDK Transport; его предоставляет Harness: процесс внутри изоляции, ограниченный JSON Lines I/O и lifecycle. Вход и выход MCPClient выполняются в одной задаче. Не используйте SDK host-spawn вместо изолированного транспорта. См. [MCP Client](../core/MCP_CLIENT.md).

### TokenCounter, ContextConfig и EventSink

Для включения токенного режима задайте AgentConfig.context=ContextConfig(context_window_tokens=..., response_tokens=...) и предоставьте CompactingHistoryStore + TokenLimitedLLMClient. ChatCompletionsClient поддерживает оба LLM-интерфейса. Размер окна и совместимость моделей выбирает доверенная сборка; Core их не угадывает.

По умолчанию счётчик приблизительный. TiktokenTokenCounter получает готовый encoding и список совместимых model IDs; Core не скачивает словари автоматически. Ни один локальный метод не гарантирует точного совпадения с chat template шлюза. Настройте резерв и запас безопасности, проверьте реальные TokenUsage. Авторитетный учёт расходов остаётся у Harness/Proxy. См. [Context Management](../core/CONTEXT_MANAGEMENT.md).

EventSink.emit получает AgentEvent с task_id, UTC timestamp и безопасными метаданными. События буферизуются и отправляются по завершении; это не streaming прогресса. Отказ экспортера не ломает задачу, каждый emit ограничен event_timeout_s. Структурированное хранение, трассы и дашборд реализует Harness.

### Каналы, очередь и lifecycle

Каналы должны отображать аутентифицированного владельца на общие user_id/conversation_id и направлять задачи в общую очередь. Worker вызывает await agent.run(request). queued/running и окончательный статус внешней отмены принадлежат Harness, а не AgentStatus Core. Для продолжения между Telegram/CLI нельзя генерировать независимые диалоги вместо общего conversation_id. Development CLI является временным инструментом и эту маршрутизацию не реализует.

Порядок одного запуска: авторизация/исключительное выполнение диалога → bound executors/permissions → tools и instruction loaders → MCP connect/discovery до freeze → CoreAgent.run → финальное сохранение → закрытие MCP и исполнителей. Общий deadline сборки/подключений до run задаёт Harness. Освобождение зависимостей должно происходить и при ошибке/отмене. Не закрывайте общий HTTP-клиент, пока другие запросы ещё активны.

## Capabilities: новый Tool

Реализация получает внешние клиенты/разрешения через DI. Не импортирует внутренний RunState и не изменяет Agent Loop. Следующий инструмент — минимальный пример без внешних эффектов:

```python
from collections.abc import Mapping

from assistant.core import (
    JsonValue,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolResult,
    WorkspaceBinding,
)
from assistant.core.tools import ToolRegistry


class EchoTool:
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="team_echo",
            description="Return supplied text without external effects.",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string", "maxLength": 1000}},
                "required": ["text"],
                "additionalProperties": False,
            },
        )

    @property
    def workspace_binding(self) -> WorkspaceBinding | None:
        return None  # Only for a tool that never accesses workspace.

    async def execute(self, arguments: Mapping[str, JsonValue], context: ToolContext) -> ToolResult:
        text = arguments.get("text")
        if not isinstance(text, str):
            return ToolResult(
                context.tool_call_id,
                False,
                error=OperationError("invalid_arguments", "Expected text."),
            )
        return ToolResult(context.tool_call_id, True, text)


registry = ToolRegistry()
registry.register(EchoTool())
# CoreAgent config must additionally allow allowed_tool_names=("team_echo",).
```

ToolDefinition содержит имя, описание и input_schema. Схема регистрируется до run и затем замораживается; её копии не предоставляют права. Используется ограниченный профиль Draft 2020-12 из [архитектуры Core](../core/ARCHITECTURE.md#19-ограниченный-профиль-json-schema). Небезопасные regex, слишком большие/сложные схемы и неподдерживаемые keywords явно отклоняются. Не удаляйте ограничения схемы ради регистрации; согласуйте совместимое определение. Локальная валидность не доказывает совместимость LLM-шлюза.

ToolContext предоставляет идентификаторы запуска и tool_call_id, не разрешения. Результат должен возвращать этот же ID: ok=True требует текст content и отсутствие error; ok=False требует безопасный OperationError и может содержать частичные данные. Ошибка не означает отсутствие внешних эффектов. Ожидаемые сбои можно поднять как ToolExecutionError с безопасным сообщением. Не выдавайте raw исключения с секретами. CancelledError не подавляйте; таймаут/отмена могут оставить неизвестный исход. Автоматические повторы изменений запрещены.

Workspace-инструмент возвращает свой binding и проверяет его до I/O; scoped-инструмент дополнительно реализует чистый instruction_directory(arguments), чтобы Core применил AGENTS.md до операции. Реальные операции выполняются через Harness executor; наличие None для workspace-инструмента недопустимо.

Внешние изменения требуют доверенных разрешений, не только allowlist. Предметную авторизацию календаря/напоминаний/GitHub определяют владельцы интеграций; метаданные модели не являются согласием. Текущий общий Tool Protocol не задаёт универсальный сервис подтверждений.

При подключении прикладного MCP-сервера Harness задаёт MCPServerConfig/MCPToolPolicy. Выполните register_tools(registry) до run и разрешите полное имя из tool_name(server_id, remote_name). Discovery и annotations не дают разрешения. Локальные filesystem/shell-MCP операции текущим профилем запрещены до доверенного брокера; EXTERNAL не является способом обойти это ограничение. Не добавляйте серверы по запросу модели.

Тестируйте Tool напрямую и через ToolDispatcher с in-memory клиентами; проверяйте схему, allowlist, binding, ошибки, ID, таймаут, отмену и отсутствие повторов. Для циклов используйте тестовый LLM с заданными ответами. Не подключайте реальные сервисы в обычные unit-тесты. Примеры таких зависимостей — [tests/core/fakes.py](../../tests/core/fakes.py); production-код не должен их импортировать.

## Порядок интеграции и приёмки

1. HistoryStore и текстовый сценарий через реальный шлюз: две реплики, общая история, безопасные ошибки и закрытие клиента.
2. WorkspaceExecutor/WritableWorkspaceExecutor: чужой binding, запрет выхода, ссылки/гонки, UTF-8/лимиты, create без overwrite, CAS и единственное точное edit; инструкции/skills до операций и после изменений.
3. CompactingHistoryStore: согласованный снимок, checksum/владелец, CAS, одинаковый повтор после первого commit, конфликт другого payload, потеря ACK, отмена и сохранность исходной истории/summary.
4. Реальные PowerShell 7+/Linux, macOS при наличии: ACL, квоты, stdout/stderr, таймаут и остановка потомков без host fallback.
5. MCP: доверенное подключение, профиль схем, pagination/call/result, allowlist/политики, отсутствие повторов и корректное закрытие.
6. Окно конкретной модели: инструкции и tools в бюджете, output cap, повторный compaction, unknown usage при ошибке, bounded attempts/deadline.
7. Каналы с общей памятью/очередью, наблюдаемость и прикладные Capabilities.

Это перечень проверок, не готовая реализация Harness. Исходное задание требует шесть направлений Core, отдельно Harness и прикладные функции; интерфейсы и тестовые адаптеры не доказывают production-готовность или получение 30 баллов. Допустимость вспомогательных библиотек преподавателем пока не подтверждена.

## Стабильность API

Существующие публичные модели/Protocol и документированные точки сборки зафиксированы как основа Core v0.1. Несовместимые изменения требуют согласования владельца Core и разработчиков Harness/Capabilities. Внутренние методы с подчёркиванием, в том числе подготовка/публикация Skills и ограничители валидации, не являются API для команды.
