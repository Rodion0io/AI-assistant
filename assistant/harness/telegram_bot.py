"""Private Telegram chat backed by the shared Harness agent and history."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from uuid import uuid4

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatType
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramNotFound,
    TelegramUnauthorizedError,
)
from aiogram.filters import Command, CommandStart
from aiogram.types import InputRichMessage, LinkPreviewOptions, Message
from aiogram.utils.token import TokenValidationError, validate_token

from assistant.core import (
    AgentRequest,
    AgentResult,
    AgentStatus,
    ContextConfig,
    HistoryConflictError,
    HistoryStoreError,
)

from .agent import run_agent
from .gateway import GatewayConfig, configure_json_logging
from .memory import MemoryDatabase, MemoryDatabaseConfig, PostgresHistoryStore
from .observability import LOGGER_NAME as TELEMETRY_LOGGER_NAME
from .observability import TracingConfigError, export_to_phoenix, mark_error, span

logger = logging.getLogger(__name__)
_TELEGRAM_TEXT_LIMIT = 4096
_TELEGRAM_RICH_TEXT_LIMIT = 32_768
_MARKDOWN = re.compile(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|[-+*][ \t]+|[0-9]+[.)][ \t]+|[>|])|[*_`~]|\]\(")
_HTML_OR_MEDIA = re.compile(r"!\[|<(?:/?[a-zA-Z][\w:-]*(?=[\s/>])|[!?])")


@dataclass(frozen=True, slots=True)
class TelegramConfig:
    token: str = field(repr=False)
    owner_id: int
    user_id: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> TelegramConfig:
        token = env.get("ASSISTANT_TELEGRAM_BOT_TOKEN", "").strip()
        try:
            validate_token(token)
        except TokenValidationError:
            raise ValueError("Укажите токен в ASSISTANT_TELEGRAM_BOT_TOKEN.") from None
        raw_owner_id = env.get("ASSISTANT_TELEGRAM_USER_ID", "").strip()
        if not raw_owner_id.isascii() or not raw_owner_id.isdecimal() or len(raw_owner_id) > 16:
            raise ValueError("Укажите числовой Telegram ID в ASSISTANT_TELEGRAM_USER_ID.")
        owner_id = int(raw_owner_id)
        if not 0 < owner_id < 2**52:
            raise ValueError("ASSISTANT_TELEGRAM_USER_ID вне диапазона Telegram ID.")
        user_id = env.get("ASSISTANT_USER_ID", "").strip()
        if not user_id:
            raise ValueError("Укажите внутренний ID владельца в ASSISTANT_USER_ID.")
        return cls(token=token, owner_id=owner_id, user_id=user_id)


def _text_chunks(text: str) -> Iterator[str]:
    # Counting UTF-16 units also keeps emoji-heavy chunks within the API limit.
    start = units = 0
    for index, character in enumerate(text):
        size = 2 if ord(character) > 0xFFFF else 1
        if units + size > _TELEGRAM_TEXT_LIMIT:
            yield text[start:index]
            start, units = index, 0
        units += size
    if start < len(text):
        yield text[start:]


async def _answer(message: Message, text: str, *, markdown: bool = False) -> None:
    with span("telegram.send") as outgoing:
        try:
            # Telegram can interpret HTML and fetch embedded media in rich messages.
            if (
                markdown
                and len(text.encode("utf-8")) <= _TELEGRAM_RICH_TEXT_LIMIT
                and _MARKDOWN.search(text)
                and not _HTML_OR_MEDIA.search(text)
            ):
                try:
                    await message.answer_rich(
                        InputRichMessage(markdown=text, skip_entity_detection=True)
                    )
                    return
                except (TelegramBadRequest, TelegramNotFound):
                    outgoing.add_event("telegram.markdown_fallback")

            for chunk in _text_chunks(text):
                if chunk.strip():
                    await message.answer(
                        chunk,
                        parse_mode=None,
                        link_preview_options=LinkPreviewOptions(is_disabled=True),
                    )
        except TelegramAPIError:
            mark_error(outgoing, "telegram_send_failed")
            logger.warning("Telegram не принял исходящее сообщение.")


def build_dispatcher(
    config: TelegramConfig,
    ask: Callable[[AgentRequest], Awaitable[AgentResult]],
    count_messages: Callable[[str, str], Awaitable[int]],
) -> Dispatcher:
    dispatcher = Dispatcher(disable_fsm=True)
    dispatcher.message.filter(
        F.chat.type == ChatType.PRIVATE, F.from_user.id == config.owner_id, ~F.from_user.is_bot
    )
    conversation_id = f"telegram:{config.owner_id}"

    @dispatcher.message(CommandStart())
    async def start(message: Message) -> None:
        await _answer(
            message, "Привет! Напишите мне сообщение. Команда /history покажет размер истории."
        )

    @dispatcher.message(Command("history"))
    async def show_history(message: Message) -> None:
        with span("telegram.history") as command:
            try:
                async with asyncio.timeout(10):
                    count = await count_messages(config.user_id, conversation_id)
            except (HistoryStoreError, TimeoutError):
                mark_error(command, "history_count_failed")
                await _answer(message, "Не удалось получить число сообщений в истории.")
                return
            await _answer(message, f"Сообщений в истории: {count}.")

    @dispatcher.message()
    async def chat(message: Message) -> None:
        if message.text is None or not message.text.strip():
            await _answer(message, "Отправьте текстовое сообщение.")
            return
        request = AgentRequest(uuid4().hex, config.user_id, conversation_id, message.text)
        with span("telegram.message", {"task_id": request.task_id}) as incoming:
            try:
                try:
                    result = await ask(request)
                except HistoryConflictError as exc:
                    if exc.error.code != "revision_conflict":
                        raise
                    # The stale transaction rolled back and Telegram's agent has no write tools.
                    incoming.add_event("history.retry", {"error.type": exc.error.code})
                    result = await ask(request)
            except HistoryStoreError as exc:
                mark_error(incoming, exc.error.code)
                await _answer(
                    message,
                    "История снова изменилась во время ответа. Отправьте сообщение ещё раз."
                    if exc.error.code == "revision_conflict"
                    else "Не удалось сохранить ответ в истории диалога.",
                )
                return
            except Exception:
                mark_error(incoming, "agent_run_failed")
                logger.warning("Сбой запуска Telegram-запроса %s.", request.task_id)
                await _answer(message, "Ассистент временно недоступен.")
                return
            if result.status == AgentStatus.COMPLETED:
                await _answer(
                    message,
                    (result.text or "").strip() or "Ассистент вернул пустой ответ.",
                    markdown=True,
                )
            else:
                code = result.error.code if result.error else "agent_failed"
                mark_error(incoming, code)
                await _answer(
                    message,
                    "Исчерпан бюджет ключа LLM-шлюза."
                    if code == "budget_exceeded"
                    else "Не удалось получить ответ от ассистента.",
                )

    return dispatcher


async def _serve(
    config: TelegramConfig, gateway: GatewayConfig, memory: MemoryDatabaseConfig
) -> int:
    async with Bot(config.token) as bot:
        if (await bot.get_webhook_info()).url:
            print("У бота активен webhook. Для запуска нужен бот без webhook.", file=sys.stderr)
            return 2
        database = MemoryDatabase(memory)
        try:
            await database.open()
            history = PostgresHistoryStore(database)
            context = ContextConfig(context_window_tokens=32_768, response_tokens=1_024)

            async def ask(request: AgentRequest) -> AgentResult:
                return await run_agent(request, history, gateway_config=gateway, context=context)

            print("Telegram-бот запущен. Для остановки нажмите Ctrl+C.", flush=True)
            await build_dispatcher(config, ask, history.count_messages).start_polling(
                bot,
                allowed_updates=["message"],
                handle_as_tasks=False,  # Serialize turns before committing the next one.
                close_bot_session=False,
            )
        finally:
            await database.close()
    return 0


def main() -> int:
    # The Bot API puts the token in URLs. Keep library request exceptions out of the logs.
    logging.getLogger("aiogram").setLevel(logging.CRITICAL)
    configure_json_logging()
    configure_json_logging(logger_name=TELEMETRY_LOGGER_NAME)
    try:
        config = TelegramConfig.from_env(os.environ)
        gateway = GatewayConfig.from_env()
        memory = MemoryDatabaseConfig.from_env()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        # Psycopg's async connections need a selector loop on Windows.
        loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
        with export_to_phoenix(os.environ.get("ASSISTANT_OTLP_ENDPOINT", "").strip()):
            return asyncio.run(_serve(config, gateway, memory), loop_factory=loop_factory)
    except TracingConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except TelegramUnauthorizedError:
        print(
            "Telegram отклонил токен бота. Проверьте ASSISTANT_TELEGRAM_BOT_TOKEN.", file=sys.stderr
        )
        return 1
    except Exception:
        print(
            "Не удалось запустить бота. Проверьте доступ к Telegram и БД памяти.", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
