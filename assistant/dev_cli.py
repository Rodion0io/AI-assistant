"""Temporary development CLI, not a production Harness interface or datastore.

Run: uv run python -m assistant.dev_cli
Requires ASSISTANT_LLM_ENDPOINT and ASSISTANT_LLM_MODEL. Optional Bearer key:
ASSISTANT_LLM_API_KEY. All dialogue data disappears when this process exits.
"""

from __future__ import annotations

import asyncio
import os
import queue
import sys
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TextIO
from uuid import uuid4

from assistant.core import (
    Agent,
    AgentConfig,
    AgentRequest,
    AgentResult,
    AgentStatus,
    HistoryConflictError,
    HistoryStoreError,
    JsonValue,
    LLMError,
    Message,
    MessageRole,
    OperationError,
    ToolContext,
    ToolDefinition,
    ToolExecutionError,
    ToolResult,
    WorkspaceBinding,
)
from assistant.core.agent import CoreAgent
from assistant.core.llm import ChatCompletionsClient
from assistant.core.tools import ToolRegistry


@dataclass(frozen=True, slots=True)
class DevelopmentConfig:
    endpoint: str
    model: str
    api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> DevelopmentConfig:
        missing = [
            name
            for name in ("ASSISTANT_LLM_ENDPOINT", "ASSISTANT_LLM_MODEL")
            if not environment.get(name, "").strip()
        ]
        if missing:
            raise ValueError("Задайте переменные окружения: " + ", ".join(missing))
        return cls(
            environment["ASSISTANT_LLM_ENDPOINT"].strip(),
            environment["ASSISTANT_LLM_MODEL"].strip(),
            environment.get("ASSISTANT_LLM_API_KEY") or None,
        )


def tool_result_contents(messages: Sequence[Message], tool_name: str) -> tuple[str, ...]:
    call_ids = {
        call.id for message in messages for call in message.tool_calls if call.name == tool_name
    }
    return tuple(
        message.content
        for message in messages
        if message.role == MessageRole.TOOL
        and message.tool_call_id in call_ids
        and message.content is not None
    )


class DevelopmentHistoryStore:
    """Volatile session history, with atomic/idempotent commit in one event loop.

    No I/O and no awaits inside mutations. Not a database, task queue, recovery
    journal, or substitute for production Harness concurrency/authorization.
    """

    def __init__(self) -> None:
        self._histories: dict[tuple[str, str], tuple[Message, ...]] = {}
        self._commits: dict[str, tuple[AgentRequest, tuple[Message, ...], AgentResult]] = {}

    async def load_history(self, user_id: str, conversation_id: str) -> Sequence[Message]:
        return deepcopy(self._histories.get((user_id, conversation_id), ()))

    def tool_results_for(self, request: AgentRequest, tool_name: str) -> tuple[str, ...]:
        commit = self._commits.get(request.task_id)
        if commit is None or commit[0] != request:
            return ()
        return tool_result_contents(commit[1], tool_name)

    async def commit_run(
        self,
        request: AgentRequest,
        messages: Sequence[Message],
        result: AgentResult,
    ) -> None:
        if result.task_id != request.task_id:
            raise HistoryStoreError(
                OperationError("task_mismatch", "Result belongs to another task.")
            )
        snapshot = deepcopy((request, tuple(messages), result))
        if request.task_id in self._commits:
            if self._commits[request.task_id] != snapshot:
                raise HistoryConflictError(
                    OperationError("history_conflict", "Task already committed.")
                )
            return
        key = (request.user_id, request.conversation_id)
        combined = self._histories.get(key, ()) + snapshot[1]
        # Enforce the public HistoryStore invariant without importing Core internals.
        pending: list[str] = []
        seen: set[str] = set()
        for message in combined:
            if message.role == MessageRole.TOOL:
                if not pending or pending.pop(0) != message.tool_call_id:
                    raise self._invalid_history()
            else:
                if pending:
                    raise self._invalid_history()
                for call in message.tool_calls:
                    if call.id in seen:
                        raise self._invalid_history()
                    seen.add(call.id)
                    pending.append(call.id)
        if pending:
            raise self._invalid_history()
        self._histories[key] = combined
        self._commits[request.task_id] = snapshot

    @staticmethod
    def _invalid_history() -> HistoryStoreError:
        return HistoryStoreError(
            OperationError("invalid_history", "History must contain paired calls.")
        )


class DemoEchoTool:
    """Explicitly permitted pure demonstration tool; no filesystem/network/code execution."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            "demo_echo",
            "Return the supplied text unchanged, without external effects.",
            {
                "type": "object",
                "properties": {"text": {"type": "string", "maxLength": 1000}},
                "required": ["text"],
                "additionalProperties": False,
            },
        )

    @property
    def workspace_binding(self) -> WorkspaceBinding | None:
        return None

    async def execute(
        self,
        arguments: Mapping[str, JsonValue],
        context: ToolContext,
    ) -> ToolResult:
        text = arguments.get("text")
        if not isinstance(text, str) or len(text) > 1000:
            raise ToolExecutionError(
                OperationError("invalid_arguments", "Expected text up to 1000 characters.")
            )
        return ToolResult(context.tool_call_id, True, text)


class _TerminalInput:
    """One read-at-a-time daemon, never the default executor's uninterruptible input.

    close() wakes an idle worker; a worker blocked in stdin stops after readline
    returns or at process exit. It never keeps asyncio.run's executor shutdown alive.
    It does not own/close the process's stdin or stdout.
    """

    def __init__(self, source: TextIO, output: TextIO) -> None:
        self._source, self._output = source, output
        self._loop = asyncio.get_running_loop()
        self._requests: queue.Queue[asyncio.Future[str] | None] = queue.Queue(maxsize=1)
        self._closed = threading.Event()
        self._pending: asyncio.Future[str] | None = None
        self._thread = threading.Thread(
            target=self._worker, name="development-cli-input", daemon=True
        )
        self._thread.start()

    async def read(self, prompt: str) -> str:
        if self._closed.is_set():
            raise EOFError
        if self._pending is not None:
            raise RuntimeError("Only one terminal read may be active.")
        print(prompt, end="", file=self._output, flush=True)
        future: asyncio.Future[str] = self._loop.create_future()
        self._pending = future
        self._requests.put_nowait(future)
        try:
            return await future
        finally:
            self._pending = None

    def close(self) -> None:
        self._closed.set()
        if self._pending is not None:
            self._pending.cancel()
        try:
            self._requests.put_nowait(None)
        except queue.Full:
            pass

    def _worker(self) -> None:
        while True:
            future = self._requests.get()
            if future is None or self._closed.is_set():
                return
            error: Exception | None = None
            try:
                line = self._source.readline()
                if not line:
                    error = EOFError()
            except (OSError, ValueError):
                line, error = "", OSError("Не удалось прочитать ввод терминала.")
            if self._closed.is_set():
                return
            try:
                self._loop.call_soon_threadsafe(self._deliver, future, line, error)
            except RuntimeError:
                return  # The loop already closed during cancellation/shutdown.

    @staticmethod
    def _deliver(future: asyncio.Future[str], line: str, error: Exception | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(line.rstrip("\r\n"))


def _terminal_text(text: str) -> str:
    """Show model text as text rather than terminal control sequences."""
    return "".join(
        char if char.isprintable() or char in "\n\t" else repr(char)[1:-1] for char in text
    )


async def run_session(
    agent: Agent,
    *,
    read_line: Callable[[str], Awaitable[str]],
    write: Callable[[str], None],
    write_error: Callable[[str], None],
    owner: str | None = None,
    conversation_id: str | None = None,
    banner: tuple[str, ...] = (
        "Development CLI. История временная. /exit — завершить; Ctrl+C — прервать и выйти.",
        "Для проверки Native Tool Calling попросите вызвать demo_echo с текстом.",
    ),
) -> int:
    """Sequential session; Ctrl+C cancels the caller and exits, not an automatic retry."""
    user_id = owner or uuid4().hex
    conversation_id = conversation_id or uuid4().hex
    for line in banner:
        write(line)
    while True:
        try:
            line = await read_line("Вы> ")
        except EOFError:
            write("Сеанс завершён.")
            return 0
        except OSError:
            write_error("Не удалось прочитать ввод. Сеанс завершён.")
            return 1
        if line.strip().lower() in ("/exit", "/quit"):
            write("Сеанс завершён.")
            return 0
        if not line.strip():
            continue
        try:
            result = await agent.run(AgentRequest(uuid4().hex, user_id, conversation_id, line))
        except ValueError:
            write_error("Запрос отклонён. Проверьте содержимое и длину сообщения.")
            continue
        except HistoryStoreError:
            write_error(
                "Ошибка сохранения истории. Сеанс остановлен без повторного запуска запроса."
            )
            return 1
        except LLMError as exc:
            write_error(_terminal_text(f"Ошибка шлюза [{exc.error.code}]: {exc.error.message}"))
            continue
        except Exception:
            write_error("Внутренняя ошибка. Сеанс остановлен.")
            return 1
        if result.status == AgentStatus.COMPLETED:
            write(_terminal_text(f"Ассистент> {result.text or ''}"))
        elif result.status == AgentStatus.CANCELLED:
            write_error("Запрос отменён. Сеанс завершён.")
            return 130
        else:
            error = result.error
            write_error(
                _terminal_text(f"Ошибка [{error.code}]: {error.message}")
                if error is not None
                else "Агент завершил запрос с ошибкой."
            )


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


async def run_console(
    agent: Agent, *, owner: str, banner: tuple[str, ...], conversation_id: str | None = None
) -> int:
    terminal = _TerminalInput(sys.stdin, sys.stdout)
    try:
        return await run_session(
            agent,
            read_line=terminal.read,
            write=print,
            write_error=_stderr,
            owner=owner,
            conversation_id=conversation_id,
            banner=banner,
        )
    finally:
        terminal.close()


async def async_main(
    environment: Mapping[str, str] | None = None,
    *,
    read_line: Callable[[str], Awaitable[str]] | None = None,
    write: Callable[[str], None] = print,
    write_error: Callable[[str], None] = _stderr,
) -> int:
    try:
        config = DevelopmentConfig.from_environment(
            os.environ if environment is None else environment
        )
    except ValueError as exc:
        write_error(str(exc))  # Variable names only, never configuration values.
        return 2
    try:
        client = ChatCompletionsClient(
            endpoint=config.endpoint, model=config.model, api_key=config.api_key
        )
    except ValueError:
        write_error("Некорректная конфигурация шлюза. Проверьте endpoint, модель и ключ доступа.")
        return 2
    async with client:
        terminal: _TerminalInput | None = None
        try:
            if read_line is None:
                terminal = _TerminalInput(sys.stdin, sys.stdout)
                read_line = terminal.read
            registry = ToolRegistry()
            registry.register(DemoEchoTool())
            agent = CoreAgent(
                config=AgentConfig(
                    config.model,
                    allowed_tool_names=("demo_echo",),
                    instructions=(
                        "Ты персональный ассистент. "
                        "Для проверки вызовов инструментов доступен demo_echo. "
                        "Вызывай его, если пользователь просит проверить этот инструмент. "
                        "Не утверждай, что инструмент выполнен, без результата его вызова."
                    ),
                ),
                llm_client=client,
                history_store=DevelopmentHistoryStore(),
                tool_registry=registry,
            )
            return await run_session(
                agent, read_line=read_line, write=write, write_error=write_error
            )
        finally:
            if terminal is not None:
                terminal.close()


def main() -> int:
    try:
        return asyncio.run(async_main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        _stderr("\nСеанс прерван.")
        return 130
    except OSError:
        return 1
    except Exception:
        _stderr("Не удалось запустить Development CLI. Проверьте окружение.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
