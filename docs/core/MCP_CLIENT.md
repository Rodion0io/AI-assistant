# MCP Client

Статус: реализован Core-клиент tools-профиля MCP. Production MCP-серверы и изолированный stdio-исполнитель Harness не реализованы. Код — [assistant/core/mcp/](../../assistant/core/mcp/), общие интерфейсы — в [CONTRACTS.md](../common/CONTRACTS.md).

Источники: [официальный MCP](https://modelcontextprotocol.io/), [официальный Python SDK](https://github.com/modelcontextprotocol/python-sdk), [SDK: протоколы](https://py.sdk.modelcontextprotocol.io/protocol-versions/), [SDK: транспорты](https://py.sdk.modelcontextprotocol.io/client/transports/), [lifecycle 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle), [tools 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/server/tools).

## Версии и границы использования SDK

Установлен и точно закреплён mcp==2.3.0; обязательный mcp-types==2.3.0 и транзитивные пакеты закреплены в uv.lock. SDK совместим с Python 3.12 и существующими зависимостями проекта. SDK v2 использует собственную зависимость httpx2; существующий httpx клиента LLM не заменён. CLI-extra не подключался. Наличие транзитивных server/HTTP/crypto-пакетов не означает реализации Harness или production MCP-сервера.

Поддерживаемый профиль Core — **MCP 2025-11-25**, с initialize, capabilities и notifications/initialized. SDK работает в mode="legacy"; согласованная версия и наличие tools проверяются до tools/list. При другой версии или отсутствии возможности tools соединение закрывается. SDK может распознавать другие редакции, но это не расширяет заявленный профиль Core.

Низкоуровневые SDK-запросы session.send_request используются для tools/list и tools/call. Высокоуровневые автоматические multi-round-trip продолжения, повторная загрузка outputSchema SDK и серверные подсказки кэша не используются. Транспортная защита до преобразования SDK отклоняет resultType, отличный от complete: поля новой редакции не превращают неизвестный результат в фиктивный успех при проекции на старый протокол. Собственные Agent Loop, реестр, диспетчер, разрешения и JSON Schema policy сохранены.

## Структура и API сборки

- config.py — frozen dataclass MCPServerConfig, MCPToolPolicy и enum MCPToolEffect.
- transports.py — ограниченный Streamable HTTP, фильтр входных сообщений и Protocol IsolatedMCPTransport для Harness.
- client.py — lifecycle MCPClient, обнаружение, MCPTool-адаптер и безопасный MCPClientError.
- __init__.py — экспорты компонента; общий contracts.py не расширялся.

Сборка создаёт конфигурации для одного WorkspaceBinding и одного запуска:

```python
from assistant.core.mcp import (
    MCPClient,
    MCPServerConfig,
    MCPToolPolicy,
    MCPToolEffect,
    tool_name,
)

config = MCPServerConfig(
    server_id="catalog",
    binding=binding,
    endpoint=trusted_endpoint,
    bearer_token=secret_from_harness,
    policies=(MCPToolPolicy("search", MCPToolEffect.READ_ONLY),),
)
async with MCPClient((config,)) as connection:
    await connection.register_tools(registry)
    # Затем CoreAgent с этим registry и явным allowlist:
    # tool_name("catalog", "search"). После run контекст закрывается.
```

Это пример сборки, не обращение к какому-либо конкретному сервису. Endpoint/токен/политики задаёт доверенный Harness, не модель. server_id — 1–16 строчных ASCII символов по шаблону [a-z][a-z0-9_]*. URL допускает HTTP(S), но запрещает userinfo, query, fragment и управляющие символы. Токен передаётся только в Authorization и исключён из repr конфигурации. Известные буквальные значения настроенных токенов в метаданных или результатах отвергаются до передачи модели; произвольные трансформации секретов сторонним сервером клиент доказать не может.

## Транспорты и ответственность Harness

Streamable HTTP использует SDK с собственной httpx2.AsyncClient, trust_env=False, TLS-проверкой, retries=0 и точным фиксированным endpoint. Прокси из окружения и автоматический OAuth отсутствуют. Redirect отклоняется до перехода, методы ограничены POST/GET/DELETE. Поддержаны JSON и SSE-ответы; JSON читается с ограничением тела до полного накопления и разбора; выбор JSON-ограничителя повторяет обработку Content-Type закреплённого SDK независимо от регистра и дополнительных параметров. SSE ограничивается по размеру события SDK, плюс проверяется размер разобранного сообщения. Размер сериализованных аргументов tools/call также проверяется до отправки. Запрашивается identity encoding, сжатые ответы отклоняются. Не выполняется автоматическая загрузка URI из результатов, схем, icons или описаний.

SDK может возобновлять GET/SSE-поток согласно протоколу. Это не повтор tools/call: новый POST для исполнения команды не создаётся. При разрыве соединения нет автоматического переподключения с повтором вызова. Старый HTTP+SSE транспорт и MCP 2026-07-28 не заявлены.

Для stdio конфигурация имеет endpoint=None и требует внедрённый IsolatedMCPTransport:

```python
class IsolatedMCPTransport(Protocol):
    @property
    def binding(self) -> WorkspaceBinding: ...
    def open(self, config: MCPServerConfig) -> Transport: ...
```

Transport — официальный SDK async context manager, возвращающий read/write потоки SessionMessage. Harness обязан запускать процесс внутри изоляции, преобразовывать UTF-8 JSON Lines stdio в эти потоки, ограничивать строки/память/stderr, проверять права и корректно завершать процесс и потомков. Команда запуска и окружение выбираются только доверенной сборкой, в MCPServerConfig поля command нет. binding должен оставаться неизменным; Core проверяет его до discovery/call и после ответа. Контекст входит/выходит в одной задаче, отмена кооперативная.

Core **не вызывает SDK stdio_client/StdioServerParameters**, subprocess или shell для запуска MCP-сервера на хосте. Без изолированного провайдера stdio-конфигурация отвергается до подключения. Поддержка SDK-совместимого изолированного канала проверена только in-memory; production stdio и песочница остаются работой Harness.

## Жизненный цикл

MCPClient рассчитан на один запуск и не переиспользуется. Допускаются до 16 уникальных серверов одного binding. Соединения открываются последовательно; отказ одного прерывает сборку и закрывает уже открытые ресурсы. Обнаружение выполняется сборкой до CoreAgent.run и замораживания registry; его время не входит в max_iterations агента, общий deadline этапа сборки должен установить Harness.

AsyncExitStack закрывает подключения в обратном порядке. Вход и выход должны выполняться в одной задаче из-за cancel scopes SDK; закрытие не переносится в shield-созданную задачу. Общий ограниченный бюджет очистки — сумма close_timeout_s серверов (5 секунд при пустом списке). Кооперативное освобождение и остановка изолированного процесса — обязательство Harness. При штатном отказе cleanup выдаётся mcp_close_failed; при исходной ошибке очистка не заменяет её. Внешняя отмена распространяется.

После закрытия MCPTool возвращает mcp_closed и не обращается к серверу. Соединения/политики не разделяются между пользователями или task_id. Изменение binding изолированного транспорта запрещает дальнейший вызов.

## Обнаружение, имена и замораживание

tools/list обходит nextCursor до None. Ограничиваются страницы, количество инструментов и размер курсора (4096 символов); повтор курсора, дубли имён и превышения явно отклоняются. Снимок всего списка кэшируется внутри MCPClient; notifications/tools/list_changed игнорируются для изменения реестра. Обновлённый список применяется через новую сборку/запуск.

Публичное имя: mcp_{server_id}__{первые 24 hex-символа SHA-256 исходного UTF-8 имени}. Имя короче 64 символов, server_id отделяет серверы; хеш-коллизии и занятые имена дополнительно проверяются. Исходное имя сохраняется для tools/call, не нормализуется с потерей идентичности. Принят ограниченный профиль remote name: 1–128 ASCII символов [A-Za-z0-9_.-]. Повторяющийся server_id отвергается до I/O.

Сначала обнаруживается и валидируется весь набор через временный ToolRegistry. При несовместимой схеме/конфликте частичный набор не публикуется. Затем без await проверяются конфликты с целевым реестром и инструменты регистрируются в однозадачной сборке. Добавлено обратно совместимое readonly-свойство ToolRegistry.is_frozen: при замороженном реестре discovery запрещено. Во время Agent Loop регистрации и скрытого tools/list нет.

## Схемы и результаты

inputSchema копируется без удаления, замены keywords или понижения редакции и используется как ToolDefinition.input_schema. Схемы проверяются существующим механизмом jsonschema: Draft 2020-12 (по умолчанию), локальные ссылки и известные format assertions. Внешние ссылки, неподдерживаемый $schema/format и некорректные схемы отклоняют сборку. При локально допустимой схеме совместимость с конкретной моделью/LLM-шлюзом по-прежнему не обещается.

outputSchema, если объявлена, компилируется той же политикой. Успешный ответ должен иметь соответствующий structuredContent. При isError=true отсутствие валидного успешного результата не подменяет исходную ошибку инструмента. taskSupport="required" отвергается; task-augmented вызовов нет.

Поддержаны только текстовые блоки и structuredContent — JSON-объект. ToolResult.content содержит JSON с server_id, исходным tool, признаком untrusted_mcp_result, массивом текстовых блоков, structuredContent и isError. Порядок текста сохраняется. Серверный isError превращается в ok=False/mcp_tool_error с сохранёнными данными. Image/audio/resource-link/embedded-resource и неизвестные варианты не отбрасываются ради частичного успеха: весь результат отклоняется. Ресурсы автоматически не запрашиваются.

Описания помечаются как недоверенные MCP metadata; они передаются в tools definitions, а не system-инструкции. Initialize.instructions не внедряются в контекст. Результат проходит существующий tool_result_message и сохраняется как обычная история вызова. Объявление инструмента сервером не является его активацией или разрешением.

## Разрешения и отсутствие обходов

Необходимы одновременно явный allowlist полного namespaced имени и MCPToolPolicy исходного имени в конфигурации сервера. Политика — доверенная классификация и отдельное разрешение вызова, привязанные к binding через конфигурацию. Неизвестный инструмент/политика запрещены по умолчанию. readOnlyHint, destructiveHint и прочие annotations не принимаются за доказательство безопасности.

READ_ONLY означает проверенное чтение/вычисление без доступа к локальным файлам/процессам пользователя; EXTERNAL — явно разрешённое действие внешнего сервиса, не обход локального workspace или shell. Harness должен проверять фактическое поведение инструментов, применять узкие серверные учётные данные, сетевые/файловые ACL и изоляцию: локальная классификация не ограничивает произвольный сервер сама по себе. Запрещено маркировать файловые/shell-действия как READ_ONLY/EXTERNAL, чтобы обойти профиль.

WORKSPACE_READ, WORKSPACE_WRITE и SHELL в текущем профиле **не исполняются**, даже при наличии allowlist и вложенных WorkspaceWritePermission/ShellPermission. Эти модели позволяют явно обозначить отказ; вложенные разрешения проверяются на тот же binding, но не заменяют отсутствующий исполняющий брокер Harness для произвольных удалённых файловых/shell-аргументов. Для локальных операций остаются существующие WorkspaceExecutor/ShellExecutor и их инструменты. Production-брокер прав MCP требует отдельного этапа; небезопасного fallback нет. Поэтому MCP-инструменты этого профиля не изменяют локальные кэши инструкций и не реализуют InstructionScopedTool.

Клиент не объявляет sampling, roots, elicitation или tasks; входящие запросы на LLM/файлы/пользователя получают отказ SDK, не вызывая компоненты Harness или модель. Logging/прочие уведомления не превращаются в действия. Ping остаётся служебным сообщением протокола. Команды, текст и ссылки сервера автоматически не исполняются.

Инфраструктурные ошибки преобразуются в фиксированные сообщения без исходных исключений, адресов и токенов. Диагностические записи SDK/HTTP в контексте MCP подавляют payload и traceback через logging.Filter + ContextVar; вне MCP-контекста поведение logger не меняется. Фильтры SDK-логгеров устанавливаются один раз, не изменяя application loggers. При обновлении SDK набор логгеров и поведение транспорта необходимо повторно проверить. Генерируемые события Core содержат только обычные безопасные метаданные инструментов.

## Лимиты и ошибки

MCPServerConfig по умолчанию: connect_timeout_s=10, discovery_timeout_s=10, call_timeout_s=30, close_timeout_s=5; max_tools=128, max_pages=16, max_schema_chars=64000, max_result_chars=64000, max_wire_bytes=1048576. max_schema_chars ограничивает сериализованное определение инструмента целиком, не только schema. Результат не обрезается с потерей семантики: превышение отклоняется. Сохраняются внешние tool_timeout_s/run deadline/max_tool_output_chars Core.

Ошибки: mcp_connection_failed, mcp_protocol_error, mcp_discovery_failed, mcp_schema_unsupported, mcp_name_conflict, mcp_limit, mcp_not_allowed, mcp_closed, mcp_timeout, mcp_call_failed, mcp_tool_error, mcp_result_unsupported, mcp_result_invalid, mcp_close_failed. Конфликт с уже занятым именем целевого ToolRegistry остаётся ValueError, frozen registry — RuntimeError. Нет автоматических повторов tools/call. Timeout/cancellation/transport failure после отправки не доказывают отсутствие внешних эффектов; даже отклонённый после вызова результат может иметь неизвестный исход.

Разрыв SSE может привести к возобновлению чтения, но не повторному исполнению. Отмена запроса не гарантирует остановки операции удалённым сервером; это ответственность реализации сервера/Harness. Сохраняются существующие правила связной истории, outcome_unknown и финального сохранения Core.

## Проверки и отложенные возможности

[Тесты MCP](../../tests/core/test_mcp.py) используют настоящий SDK с контролируемым peer в памяти и httpx2.MockTransport для JSON/SSE. Реальные внешние сервисы и host subprocess запрещены фикстурой. Проверены инициализация, capabilities, пагинация, несколько серверов, схемы/конфликты, текст/structuredContent/isError, права, таймауты/отмена, закрытие, защита секретов, отсутствие повторов и интеграция Agent Loop.

Не реализованы production-серверы/stdio-Harness, MCP Resources, Prompts, Sampling, Elicitation, Roots, Tasks/MRT, OAuth discovery/refresh, auto-reconnect с повтором действий, live-перерегистрация, редакция 2026-07-28, мультимодальные результаты и локальные файловые/shell-MCP вызовы. Compaction и прикладные интеграции остаются отдельными этапами.


## Взаимодействие с Context Management

Определения MCP-инструментов и результаты учитываются в общем [токенном бюджете](CONTEXT_MANAGEMENT.md). Суммаризация не получает tools и не вызывает MCP; при сжатии старых завершённых фрагментов сохраняется целостность call/result, исходная история не удаляется. Уже выполненные MCP-действия не повторяются вследствие compaction.


InputSchema и outputSchema дополнительно ограничены единым [ресурсным профилем Core](ARCHITECTURE.md#19-ограниченный-профиль-json-schema): размеры/структура, раскрытие ссылок, безопасные regex и счётчик работы. Неподдерживаемые схемы явно отклоняют discovery до публикации; превышение при проверке output не повторяет tools/call. Жёсткая CPU-изоляция валидатора не обещается.
