"""Private Telegram chat backed by the shared Harness agent and history."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, field
from uuid import uuid4

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError, TelegramUnauthorizedError
from aiogram.filters import Command, CommandStart
from aiogram.types import LinkPreviewOptions, Message
from aiogram.utils.token import TokenValidationError, validate_token

from assistant.core import AgentRequest, AgentResult, AgentStatus, ContextConfig, HistoryStoreError

from .agent import run_agent
from .gateway import GatewayConfig, configure_json_logging
from .memory import MemoryDatabase, MemoryDatabaseConfig, PostgresHistoryStore

logger = logging.getLogger(__name__)
_TELEGRAM_TEXT_LIMIT = 4096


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


async def _answer(message: Message, text: str) -> None:
    try:
        for chunk in _text_chunks(text):
            if chunk.strip():
                await message.answer(
                    chunk,
                    parse_mode=None,
                    link_preview_options=LinkPreviewOptions(is_disabled=True),
                )
    except TelegramAPIError:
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
        try:
            async with asyncio.timeout(10):
                count = await count_messages(config.user_id, conversation_id)
        except (HistoryStoreError, TimeoutError):
            await _answer(message, "Не удалось получить число сообщений в истории.")
            return
        await _answer(message, f"Сообщений в истории: {count}.")

    @dispatcher.message()
    async def chat(message: Message) -> None:
        if message.text is None or not message.text.strip():
            await _answer(message, "Отправьте текстовое сообщение.")
            return
        request = AgentRequest(uuid4().hex, config.user_id, conversation_id, message.text)
        try:
            result = await ask(request)
        except HistoryStoreError:
            await _answer(message, "Не удалось сохранить ответ в истории диалога.")
            return
        except Exception:
            logger.warning("Сбой запуска Telegram-запроса %s.", request.task_id)
            await _answer(message, "Ассистент временно недоступен.")
            return
        if result.status == AgentStatus.COMPLETED:
            await _answer(message, (result.text or "").strip() or "Ассистент вернул пустой ответ.")
        elif result.error is not None and result.error.code == "budget_exceeded":
            await _answer(message, "Исчерпан бюджет ключа LLM-шлюза.")
        else:
            await _answer(message, "Не удалось получить ответ от ассистента.")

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
        return asyncio.run(_serve(config, gateway, memory), loop_factory=loop_factory)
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
