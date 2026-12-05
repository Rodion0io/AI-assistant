# Component Contracts

> Статус: контракты Core v0.1 утверждены. Будущие интерфейсы ниже не являются стабильным API и не реализованы. Реализован Native Tool Calling с последовательным исполнением инструментов; интерфейс чтения сохранён, добавлено согласованное расширение записи. Политика Draft 2020-12, локальных ссылок и format описана в спецификации Core.

Контекст: [OVERVIEW.md](OVERVIEW.md), [TECH_STACK.md](TECH_STACK.md), [ARCHITECTURE.md](ARCHITECTURE.md). Подробная семантика v0.1: [Core Architecture](../core/ARCHITECTURE.md). Формальные объявления: [contracts.py](../../assistant/core/contracts.py); публичный импорт — `assistant.core` ([экспорты](../../assistant/core/__init__.py)).

## 1. Общие правила v0.1

Core определяет общие модели и Protocol; Harness и Capabilities используют их, не создавая несовместимые копии. Python 3.12, dataclasses, enum, typing.Protocol и async I/O; общие публичные контракты в contracts.py используют только стандартную библиотеку. SDK-специфичный интерфейс транспорта MCP вынесен в компонент mcp. Изменения API согласуются с владельцем Core и потребителями; документация, код и тесты обновляются вместе.

Идентификаторы user_id/conversation_id/task_id/tool_call_id — непрозрачные непустые строки. Harness генерирует глобально уникальный task_id и проверяет авторизацию пользователя и диалога. Время событий — UTC с явным timezone. JSON копируется на границах; frozen dataclass не замораживает вложенные контейнеры. Секреты не передаются модели и не включаются в ошибки/события.

## 2. Утверждённые публичные модели v0.1

| Модель | Поля / назначение |
| --- | --- |
| AgentRequest | task_id, user_id, conversation_id, text, target_directory="." |
| AgentResult | task_id, status, text, error; успех требует text без error, отказ/отмена требуют error |
| AgentConfig | model, instructions; max_iterations=20; таймауты и лимиты; allowed_tool_names=(); context=None для legacy-режима |
| Message | role, content, tool_calls (кортеж), tool_call_id |
| ToolDefinition | name, description, input_schema (JSON Schema) |
| ToolCall | id, name, arguments_json (исходная строка, включая невалидный JSON) |
| ToolContext | task_id, user_id, conversation_id, tool_call_id |
| WorkspaceBinding | task_id, user_id, conversation_id; require_match(request/context) |
| ToolResult | tool_call_id, ok, content, error |
| LLMResponse | message, finish_reason, usage, request_id |
| TokenUsage | input_tokens, output_tokens, total_tokens; неизвестные значения None |
| OperationError | code, безопасное message, retryable |
| AgentEvent | task_id, kind, UTC timestamp, JSON payload |
| FileEntry | name, относительный path, kind |

Enum: MessageRole(system/user/assistant/tool), AgentStatus(completed/failed/cancelled), FinishReason(stop/tool_calls/length/blocked/unknown), FileKind(file/directory/symlink), EventKind. JsonValue — JSON-совместимый рекурсивный тип.

Tool calls принадлежат assistant-сообщению; tool_call_id — только tool-сообщению. Каждый сохранённый вызов имеет ровно один следующий результат в порядке вызовов до следующего обычного сообщения; IDs вызовов не повторяются в истории. Входные HTTP/MCP данные должны проверяться адаптерами: Python-аннотации не являются полной runtime-валидацией.

## 3. Утверждённые интерфейсы v0.1

Сигнатуры без сокращений находятся в [contracts.py](../../assistant/core/contracts.py).

| Protocol | Операции | Владелец реализации |
| --- | --- | --- |
| Agent | async run(request) → AgentResult | Core |
| LLMClient | async complete(messages, tools, *, model) → LLMResponse | Core, клиент шлюза |
| HistoryStore | async load_history(user_id, conversation_id) → Sequence[Message]; async commit_run(request, messages, result) → None | Harness |
| Tool | definition; workspace_binding; async execute(arguments, context) → ToolResult | Core / Capabilities |
| InstructionScopedTool | Tool + instruction_directory(arguments) → str без I/O после валидации | Core / Capabilities |
| WorkspaceExecutor | binding; async read_file(path) → str; async list_directory(path) → Sequence[FileEntry] | Harness |
| WritableWorkspaceExecutor | WorkspaceExecutor + read_file_snapshot, write_file, edit_file; атомарные проверки и публикация | Harness |
| ShellExecutor | binding, available_shells; async execute(request, *, permission) → ShellResult | Harness |
| EventSink | async emit(event) → None | Harness |

### Agent и Harness worker

Один RunState на запуск. Core инициирует загрузку, меняет локальную историю и вызывает сохранение. Harness обеспечивает постоянное хранение, один активный запуск для одного диалога, авторизацию, очередь и доставку результата. queued/running не входят в AgentStatus.

Внешняя отмена через Task.cancel() распространяется как asyncio.CancelledError. Core отвечает за ограниченную попытку сохранения связной истории, Harness — за конечный статус cancelled. Таймаут run возвращает failed/run_timeout при успешном сохранении. Ошибка сохранения поднимает HistoryStoreError; при отмене ошибка записи не подменяет CancelledError.

### LLMClient и шлюз

OpenAI-compatible Chat Completions, один нестриминговый ответ, native tools. model задаётся конфигурацией; endpoint и ключи — при сборке клиента. Реализованный [ChatCompletionsClient](../../assistant/core/llm.py) нормализует роли, finish_reason, usage и ошибки, не исполняет инструменты. Endpoint и аутентификацию задаёт доверенная сборка; redirects, обращения по умолчанию к провайдерам и повторы запрещены. Клиент владеет HTTP-пулом; Harness закрывает его после завершения запросов. Политика транспорта и wire-формата описана в [архитектуре Core](../core/ARCHITECTURE.md). Все обращения к моделям — через LiteLLM Proxy; фактические расходы и бюджеты — Harness/шлюз. Повторов в Core v0.1 нет. Размер окна и особенности моделей согласуются с владельцем шлюза до интеграции.

### HistoryStore

load_history возвращает независимую связную историю для пары user_id/conversation_id. commit_run принимает только дельту новых сообщений, соответствующий запрос и терминальный результат. Запись дельты и результата атомарна. Ключ идемпотентности — task_id: та же запись — no-op, другое содержимое или владелец — HistoryConflictError без изменения хранилища. Повтор commit не означает повтор исполнения агента.

Штатная запись ограничена history_timeout_s и deadline. При deadline/отмене предоставляется отдельный final_save_timeout_s (по умолчанию 5 секунд). Core закрывает незавершённые tool calls явными ошибками без фиктивного успеха. Отмена/авария не гарантирует успешный commit. После сбоя активная задача автоматически не исполняется заново; восстановление после внешнего эффекта в v0.1 не обещается.

### Tools и WorkspaceExecutor

В реестр включаются только доверенные реализации; разрешённые имена задаются явным allowlist (по умолчанию пустым). По умолчанию — только инструменты без внешних изменений. Для write_file/edit_file требуется доверенный WorkspaceWritePermission на конкретные пути текущего запуска; для execute_shell — отдельный ShellPermission и исполняющий изолированный ShellExecutor. Проверка аргументов относится к диспетчеру; имена уникальны; вызовы последовательны. Схемы при регистрации и аргументы до исполнения проверяются jsonschema по Draft 2020-12; внешние ссылки запрещены, неподдерживаемые format отклоняются при регистрации. Точная политика — в [спецификации Core](../core/ARCHITECTURE.md). Локальная валидность схемы не подтверждает её совместимость с LLM-шлюзом. Результат связан с исходным tool_call_id.

WorkspaceExecutor создаётся Harness заново для одного запуска и имеет неизменяемый WorkspaceBinding. Привязанные инструменты создаются для него, не переиспользуются между запусками и показывают ту же привязку через workspace_binding. None допускается только workspace-free инструменту. Core проверяет scope до run и диспетчеризации; инструмент — до I/O. Несовпадение user_id, conversation_id или task_id запрещает доступ с WorkspaceAccessError. Binding — проверяемая идентичность, не токен авторизации.

Корень workspace определяется Harness по аутентифицированному пользователю; не выбирается моделью и не меняется во время run. Исполнитель проверяет относительные пути, symlink, права и размеры; после остановки операций Harness освобождает ресурсы. Ни прямого доступа к хосту, ни fallback при отказе песочницы. Жизненный цикл подробно описан в [Core Architecture](../core/ARCHITECTURE.md).

### EventSink и исключения

События: agent.started/completed/failed/cancelled, llm.requested/completed, tool.started/completed. В payload — безопасные метаданные; tool_call_id и request_id при наличии. EventSink ограничен event_timeout_s; временный отказ не ломает задачу.

DependencyError содержит OperationError. Подклассы: LLMError, HistoryStoreError, HistoryConflictError, ToolExecutionError, WorkspaceAccessError. Таймауты нормализуются кодами соответствующей операции; внешняя отмена не оборачивается в DependencyError. Неожиданные ошибки реализации не выдаются модели как успешный результат. Все коды и правила завершения приведены в [Core Architecture](../core/ARCHITECTURE.md).

## 4. Контракты следующих версий — НЕ утверждены как API v0.1

| Область | Требуется дальнейшее проектирование |
| --- | --- |
| MCP следующих этапов | Production stdio-Harness, локальный permission broker, дополнительные возможности/редакции; текущий tools-профиль описан ниже |
| Долговременная память | MemoryItem, search/save_memory, векторный поиск, embeddings через шлюз |
| Изменяющие инструменты | Политика разрешений и подтверждений, идемпотентность внешних эффектов |
| Production Shell / пользовательский код | Реальные адаптеры ShellExecutor, песочница, остановка процессов и права ОС |
| Восстановление | Журнал операций, checkpoints, возобновление после аварии |
| События | Дополнительные события будущих подсистем |

Это обязательные последующие возможности проекта там, где они требуются заданием, а не исключённые требования. Старые предварительные MemoryStore/ExecutionResult не публикуются как API v0.1. Согласованные интерфейсы исполнения Shell описаны в разделе 9. Очередь на PostgreSQL принадлежит Harness; её внешний API и схема БД не входят в Core.

## 5. Разработка и совместимость

Harness и Capabilities уже могут использовать публичные типы и Protocol v0.1. [Контрактные тесты](../../tests/core/test_contracts.py) и [явные тестовые зависимости](../../tests/core/fakes.py) показывают семантику без внешних сервисов. Они не являются production-реализациями. Native Tool Calling реализован в [CoreAgent](../../assistant/core/agent.py), [реестре](../../assistant/core/tools/registry.py) и [диспетчере](../../assistant/core/tools/dispatcher.py). Невалидный запрос отклоняется до I/O с ValueError. На последней итерации новый пакет не исполняется; при остановке принятые вызовы закрываются явными ошибками без фиктивного успеха. События доставляются по порядку после попытки сохранения, вне рабочего deadline, с ограничением времени каждого emit. Точные ограничения приведены в [спецификации Core](../core/ARCHITECTURE.md). Изменения утверждённого API требуют обсуждения и синхронного обновления потребителей.


## 6. Встроенные инструменты workspace

read_file, list_directory и directory_tree реализованы через неизменённые Tool и WorkspaceExecutor. Привязка проверяется до I/O, доступ разрешается существующим allowlist. FileEntry.path интерпретируется как путь от корня workspace, FileEntry.name — имя непосредственного ребёнка каталога. Схемы, лимиты, обработка ошибок и границы безопасности описаны в [архитектуре Core](../core/ARCHITECTURE.md#12-встроенные-файловые-инструменты-чтения).

Согласованы и реализованы FileWriteMode(create/replace), FileSnapshot(content, revision, encoding), TextEdit(old_text, new_text), FileMutationResult(path, created, revision, bytes_written) и WorkspaceWritePermission(binding, paths). Экспорты доступны из assistant.core. WritableWorkspaceExecutor расширяет неизменённый WorkspaceExecutor; старые исполнители чтения не обязаны реализовывать новые методы.

read_file_snapshot(path, *, max_bytes) возвращает связный снимок. write_file(path, content, *, mode, expected_revision=None, max_bytes) атомарно создаёт отсутствующий файл либо заменяет существующий при совпадении обязательной ревизии. edit_file(path, edit, *, expected_revision, max_bytes) атомарно проверяет ревизию и ровно одно буквальное совпадение, затем публикует замену. Обе операции возвращают FileMutationResult. max_bytes ограничивает итоговый UTF-8 размер до публикации. Никакого read-then-write CAS в Core нет.

read_file с include_revision=true предоставляет снимок модели, обычное чтение остаётся совместимым. Ревизия — безопасный непрозрачный токен 1–256 символов [A-Za-z0-9_-], новое поколение при каждой публикации. Разрешение передаётся только конструктору инструмента доверенной сборкой; дополнительно сохраняется allowlist. Наличие инструмента в реестре не разрешает запись.

Подробные правила ошибок, атомарности, конкурентности, неизвестного исхода при отмене и обязательства Harness изложены в [согласованной спецификации файловых изменений](../core/FILE_MUTATIONS_PROPOSAL.md). Это не реализация песочницы и не полная политика интерактивных подтверждений.


## 7. Иерархические workspace-инструкции

Согласованы AgentRequest.target_directory со значением по умолчанию "." и расширяющий Protocol InstructionScopedTool.instruction_directory(arguments). Старые четырёхпозиционные запросы и Tool без расширения совместимы. Каталог определяет область инструкций, но не меняет базу путей инструментов или разрешения.

CoreAgent принимает необязательный instructions_loader: AgentsLoader через DI. Загрузчик использует неизменённый WorkspaceExecutor и WorkspaceBinding, создаёт изолированную сессию кэша для каждого run. WorkspaceInstruction(source_path, scope_directory, content) и AgentsLoader доступны из assistant.core.instructions. Общие модели запроса и InstructionScopedTool экспортируются из assistant.core.

Применимый набор загружается до LLM и до операции в новой области. Если он не изменился, отдельного перепланирования нет. Если изменился, текущий вызов получает instruction_scope_changed без исполнения, остаток пакета — not_executed, а следующий LLM-запрос получает обновлённый контекст в пределах прежних max_iterations/deadline. Ошибка загрузки запрещает выполнение операции. Уже исполненные действия автоматически не повторяются.

Workspace-инструкции не являются системными и не сохраняются как пользовательские сообщения истории. Снимки файлов/отсутствия кэшируются в пределах run; попытки записи AGENTS.md встроенными инструментами инвалидируют источник даже при неизвестном исходе. Полная семантика лимитов, актуальности, безопасности и ограничений — в [AGENTS_LOADER.md](../core/AGENTS_LOADER.md).


## 8. Agent Skills

Общие Protocol и модели contracts.py не расширялись. SkillsCatalog и LoadSkillTool находятся в assistant.core.instructions.skills; LoadSkillTool реализует существующие Tool и InstructionScopedTool. CoreAgent получил необязательную DI-зависимость skills_catalog, совпадающую с экземпляром каталога зарегистрированного LoadSkillTool. Пара связывается для одного WorkspaceBinding и одного запуска; повторное использование каталога запрещено.

Каталог обнаруживается только при разрешённом load_skill и передаёт модели name/description/source_path с номером поколения. Полное содержимое запрашивается через обычный native tool call. Автоматически сформированный блок каталога не сохраняется как user-сообщение; запрошенные результаты load_skill сохраняются как tool-история. Ни optional allowed-tools, ни текст навыка не изменяют разрешения.

Попытки встроенных инструментов записи изменить файлы в настроенных коллекциях инвалидируют каталог и активации, включая неопределённый исход. При включённых AGENTS.md соблюдается существующая preflight-проверка области навыка. Формат, лимиты, правила дубликатов, кэширования и обязательства Harness описаны в [SKILLS_LOADER.md](../core/SKILLS_LOADER.md).


## 9. Shell и OS Tools

Обратно совместимо добавлены ShellExecutor, ShellType(bash/pwsh/zsh), ShellRequest, ShellResult и ShellPermission; они экспортируются из assistant.core. WorkspaceExecutor/WritableWorkspaceExecutor не менялись. ExecuteShellTool в assistant.core.tools реализует Tool и InstructionScopedTool, использует исключительно внедрённый ShellExecutor и объявляет область working_directory.

ShellRequest содержит binding, tool_call_id, command, shell, working_directory, timeout_s и max_output_chars. ShellResult содержит tool_call_id, stdout, stderr, exit_code и признаки timed_out/output_truncated/outcome_unknown. ShellPermission содержит binding, точные shells/working_directories и необязательный вложенный WorkspaceWritePermission. По умолчанию исполнение запрещено; дополнительно необходим allowlist. Инструкции не выдают прав. Cwd — начальный каталог, не файловая граница: Harness обеспечивает реальные read/write ACL, default-denied сеть, изоляцию и остановку потомков. Без вложенного разрешения workspace доступен только на чтение; при невозможности обеспечить права исполнитель отказывает до запуска.

Ненулевой exit_code — ошибочный ToolResult с сохранённым ShellResult. Таймаут/сбой после старта может иметь неизвестный исход; отмена распространяется, повторов и отката нет. Core не запускает процессы на хосте. После shell-попытки кэши инструкций и навыков консервативно сбрасываются. Контракты, лимиты, lifecycle и обязательства Harness приведены в [SHELL_TOOLS.md](../core/SHELL_TOOLS.md). Production-исполнители и поддержка конкретной ОС пока не реализованы/не проверены.


## 10. MCP tools-профиль

В assistant.core.mcp опубликованы MCPServerConfig, MCPToolPolicy, MCPToolEffect, MCPClient, MCPTool, MCPClientError и IsolatedMCPTransport. Общие Agent/Tool/WorkspaceExecutor/ShellExecutor не изменены. В ToolRegistry добавлено readonly-свойство is_frozen, позволяющее сборке запретить позднее обнаружение.

MCPClient является async context manager одного WorkspaceBinding/run; открытие и закрытие выполняются в одной задаче. register_tools(registry) обнаруживает/проверяет полный снимок до замораживания, затем публикует его без await. Схемы передаются без потери семантики и проверяются существующей Draft 2020-12 policy; outputSchema также валидируется локально. Полные namespaced имена строит tool_name(server_id, remote_name).

Конфигурация/токены/политики поступают только от доверенной сборки. Обнаружение и annotations не дают разрешения: необходимы allowlist и отдельная политика имени инструмента. Локальные filesystem/shell MCP-действия остаются запрещены до production-брокера Harness, даже с вложенными грантами; существующие файловые и shell-разрешения не обходятся. Клиент не обслуживает server-initiated LLM/roots/user interaction.

HTTP использует официальный SDK; stdio требует IsolatedMCPTransport.open(config) → SDK Transport с неизменным binding. Harness отвечает за изоляцию, процесс, JSON Lines, ACL и lifecycle. В Core нет host-spawn или fallback. Профиль, поля, таймауты, нормализация и ограничения описаны в [MCP_CLIENT.md](../core/MCP_CLIENT.md).


## 11. Context Management и Context Compaction — утверждено и реализовано

Существующие LLMClient и HistoryStore не изменены. В [contracts.py](../../assistant/core/contracts.py) добавлены и экспортированы из assistant.core:

| Тип | Контракт |
| --- | --- |
| ContextConfig | context_window_tokens, response_tokens, summary_tokens=512, safety_tokens=128, compaction_threshold=0.8, max_compaction_attempts=3, preserve_recent_turns=1 |
| TokenEstimate | tokens ≥ 0, method; все методы являются явно обозначенной оценкой серверного запроса |
| TokenCounter | count(messages, tools, *, model) → TokenEstimate |
| TokenLimitedLLMClient | LLMClient + async complete_with_budget(messages, tools, *, model, max_output_tokens) → LLMResponse |
| ContextSummary | user_id, conversation_id, end (исключающая граница префикса), source_checksum (SHA-256), content |
| HistorySnapshot | messages (отделённый tuple исходных сообщений), revision (непрозрачная непустая строка), summary=None |
| CompactingHistoryStore | HistoryStore + load_context_snapshot и commit_compacted_run |

Токенный режим включается AgentConfig.context и требует расширенные LLM/history зависимости. Без него прежний символьный режим сохраняется. ChatCompletionsClient поддерживает оба LLM-интерфейса; output_limit_field задаётся доверенной конфигурацией шлюза без автоматических повторов.

`load_context_snapshot(user_id, conversation_id)` атомарно возвращает историю, ревизию и summary. `commit_compacted_run(request, messages, result, *, expected_revision, summary_update)` атомарно добавляет **исходную** дельту и результат с обновлением отдельного summary; None сохраняет прежний summary. Исходная история не удаляется. При новом task_id обязателен CAS ревизии. Для уже сохранённого task_id сначала проверяется весь payload: идентичный повтор успешен независимо от изменившейся после первого commit ревизии; другой payload вызывает HistoryConflictError. Payload включает expected_revision и summary_update. Пространство task_id общее с legacy commit_run; обе операции меняют ревизию, legacy не удаляет summary.

Harness авторизует владельца, проверяет целостность сообщений, task_id результата, принадлежность summary диалогу, границу и checksum префикса и выполняет проверки/публикацию одной транзакцией. Сбой не должен публиковать часть записи. Сохраняется требование одного активного запуска на диалог. При отмене Core пытается сохранить фиксированный payload в отдельный final_save_timeout_s; итоговый статус задачи принадлежит Harness. Production-хранилище не реализовано.

Контрольная сумма считается детерминированно по всем полям исходных Message, с сортировкой ключей JSON, UTF-8 без Unicode-нормализации; точный алгоритм v1 и обязательства Harness приведены в [CONTEXT_MANAGEMENT.md](../core/CONTEXT_MANAGEMENT.md#обязательства-разработчика-harness). Summary проверяется до применения и остаётся недоверенным производным содержимым. Новая версия принимается только при строгом уменьшении оценки контекста. Текущий run, системные инструкции, актуальные AGENTS.md и активные SKILL.md не сжимаются.

Суммаризация не получает инструменты, расходует max_iterations/deadline/TokenUsage и оставляет итерацию для основного запроса. Порог 80% мягкий; отсутствие прогресса при допустимом бюджете не блокирует основной запрос. Отказ шлюза context_limit разрешает только ограниченное принудительное сжатие с уменьшением контекста. Добавлено EventKind.CONTEXT_COMPACTED (context.compacted), без текста истории/summary. Полная спецификация лимитов, ошибок и точности — [Context Management](../core/CONTEXT_MANAGEMENT.md).


## Стабильная основа командной интеграции

Существующий API Core v0.1 зафиксирован как основа Harness и Capabilities. Сигнатуры, модели и гарантии на заключительном этапе не изменялись. Несовместимые изменения после передачи согласуются с владельцем Core и разработчиками потребляющих компонентов; будущие интерфейсы не становятся стабильными только из-за упоминания в этом документе. Примеры сборки, lifecycle и порядок проверок — [INTEGRATION.md](INTEGRATION.md).

Валидация использует ограниченный профиль Draft 2020-12 с явным отказом неподдерживаемых схем и превышений ресурсных лимитов; точные пределы — [архитектура Core](../core/ARCHITECTURE.md#19-ограниченный-профиль-json-schema). Общий Tool Protocol не расширен. Для встроенного LoadSkillTool Dispatcher использует внутреннюю подготовку и публикует активацию только после принятия нормализованного результата; отклонённое тело не передаётся через активные инструкции. При прямом использовании LoadSkillTool.execute вне Dispatcher вызывающая сборка отвечает за собственную политику принятия результата.
