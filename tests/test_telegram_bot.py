from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage, SendRichMessage
from aiogram.types import Update, WebhookInfo

from assistant.core import (
    AgentRequest,
    AgentResult,
    AgentStatus,
    HistoryConflictError,
    HistoryStoreError,
    OperationError,
)
from assistant.dev_cli import run_session
from assistant.harness import telegram_bot
from assistant.harness.channels import telegram_conversation_id
from assistant.harness.gateway import GatewayConfig
from assistant.harness.memory import MemoryDatabaseConfig
from assistant.harness.memory.commands import memory_command
from assistant.harness.memory.long_term import MemoryKind
from assistant.harness.telegram_bot import TelegramConfig, build_dispatcher

TOKEN = "123456:example-test-token"
OWNER = 42


@pytest.mark.asyncio
async def test_remember_preserves_every_preference_in_the_message() -> None:
    memory = AsyncMock()
    content = "Я люблю мороженое и автомобили"
    request = AgentRequest("task", "owner", "telegram:42", f"Запомни {content}")
    assert await memory_command(memory, request) == f"Запомнил: {content}"
    memory.save.assert_awaited_once_with(
        "owner",
        content,
        kind=MemoryKind.PREFERENCE,
        source_conversation_id="telegram:42",
        source_task_id="task",
    )
    memory.list_recent.return_value = [type("Entry", (), {"content": content})()]
    query = AgentRequest("next", "owner", "telegram:42", "что я люблю?")
    assert await memory_command(memory, query) == f"Сохранённые предпочтения:\n• {content}"
    english = AgentRequest("other", "owner", "telegram:42", "what do i like?")
    assert await memory_command(memory, english) == f"Saved preferences:\n• {content}"


@pytest.mark.asyncio
async def test_cli_uses_the_same_dialogue_as_telegram(replies: list[SendMessage]) -> None:
    requests: list[AgentRequest] = []

    async def ask(request: AgentRequest) -> AgentResult:
        requests.append(request)
        return AgentResult(request.task_id, AgentStatus.COMPLETED, "Готово")

    config = TelegramConfig(TOKEN, OWNER, "owner")
    async with Bot(TOKEN) as bot:
        await build_dispatcher(config, ask, unexpected_count).feed_update(
            bot, update(1, "Я люблю мороженое")
        )
    lines = iter(["Что я люблю?", "/exit"])
    errors: list[str] = []
    assert (
        await run_session(
            AsyncMock(run=AsyncMock(side_effect=ask)),
            read_line=AsyncMock(side_effect=lambda _: next(lines)),
            write=lambda _: None,
            write_error=errors.append,
            owner=config.user_id,
            conversation_id=telegram_conversation_id(config.owner_id),
        )
        == 0
    )
    assert not errors
    assert len(requests) == 2
    assert {(req.user_id, req.conversation_id) for req in requests} == {("owner", "telegram:42")}
    assert requests[0].task_id != requests[1].task_id


@pytest.mark.asyncio
async def test_bot_routes_web_search_and_tsu_schedule_to_their_tools(
    monkeypatch: pytest.MonkeyPatch, replies: list[SendMessage]
) -> None:
    @asynccontextmanager
    async def open_calendar() -> AsyncIterator[None]:
        yield None

    async def poll(dispatcher: Dispatcher, bot: Bot, **_kwargs: object) -> None:
        await dispatcher.feed_update(bot, update(1, "Найди в интернете документацию Python"))
        await dispatcher.feed_update(bot, update(2, "Привет"))
        await dispatcher.feed_update(
            bot, update(3, "Найди в интернете расписание группы 972303 на 7 декабря 2026 года")
        )

    run = AsyncMock(
        side_effect=lambda request, *_args, **_kwargs: AgentResult(
            request.task_id, AgentStatus.COMPLETED, "Готово"
        )
    )
    monkeypatch.setenv("SEARXNG_BASE_URL", "http://127.0.0.1:8080")
    monkeypatch.setattr(telegram_bot, "open_calendar", open_calendar)
    monkeypatch.setattr(telegram_bot, "MemoryDatabase", lambda _: AsyncMock())
    monkeypatch.setattr(
        Bot,
        "get_webhook_info",
        AsyncMock(
            return_value=WebhookInfo(url="", has_custom_certificate=False, pending_update_count=0)
        ),
    )
    monkeypatch.setattr(Dispatcher, "start_polling", poll)
    monkeypatch.setattr(telegram_bot, "run_agent", run)

    assert (
        await telegram_bot._serve(
            TelegramConfig(TOKEN, OWNER, "owner"),
            GatewayConfig("http://gateway/v1/chat/completions", "model", "test-key"),
            MemoryDatabaseConfig("postgresql://test@localhost/test"),
        )
        == 0
    )
    search, normal, schedule = run.await_args_list
    assert {tool.definition.name for tool in search.kwargs["tools"]} == {
        "web_search",
        "tsu_schedule",
    }
    assert search.kwargs["required_first_tool"] == "web_search"
    assert normal.kwargs["required_first_tool"] is None
    assert schedule.kwargs["required_first_tool"] == "tsu_schedule"
    assert [reply.text for reply in replies] == ["🌐 Поиск выполнен.\n\nГотово", "Готово", "Готово"]


async def unexpected_count(_user_id: str, _conversation_id: str) -> int:
    pytest.fail("Unexpected history lookup")


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> list[SendMessage]:
    sent: list[SendMessage] = []

    async def send(_bot: Bot, method: SendMessage) -> None:
        assert isinstance(method, SendMessage)
        sent.append(method)

    monkeypatch.setattr(Bot, "__call__", send)
    return sent


def update(
    number: int,
    text: str,
    *,
    sender: int | None = OWNER,
    chat_type: str = "private",
    is_bot: bool = False,
) -> Update:
    return Update.model_validate(
        {
            "update_id": number,
            "message": {
                "message_id": number,
                "date": 1_700_000_000,
                "chat": {"id": OWNER if chat_type == "private" else -1001, "type": chat_type},
                "from": (
                    {"id": sender, "is_bot": is_bot, "first_name": "Test"}
                    if sender is not None
                    else None
                ),
                "text": text,
            },
        }
    )


@pytest.mark.asyncio
async def test_only_owner_in_private_chat_can_use_bot(replies: list[SendMessage]) -> None:
    async def ask(_request: AgentRequest) -> AgentResult:
        pytest.fail("Unauthorized update reached the agent")

    dispatcher = build_dispatcher(
        TelegramConfig(TOKEN, OWNER, "internal-owner"), ask, unexpected_count
    )
    async with Bot(TOKEN) as bot:
        for item in (
            update(1, "/start", sender=123),
            update(2, "Hi", sender=123),
            update(3, "Hi", chat_type="group"),
            update(4, "Hi", sender=None),
            update(5, "Hi", is_bot=True),
            update(6, "/history", sender=123),
            update(7, "/history", chat_type="group"),
        ):
            await dispatcher.feed_update(bot, item)
    assert replies == []


@pytest.mark.asyncio
async def test_dialog_uses_stable_identity_and_sends_plain_text(
    replies: list[SendMessage],
) -> None:
    requests: list[AgentRequest] = []
    answer = "<b>длинный ответ</b>" + "👍" * 2500

    async def ask(request: AgentRequest) -> AgentResult:
        requests.append(request)
        return AgentResult(request.task_id, AgentStatus.COMPLETED, answer)

    config = TelegramConfig(TOKEN, OWNER, "internal-owner")
    async with Bot(TOKEN) as bot:
        await build_dispatcher(config, ask, unexpected_count).feed_update(bot, update(1, "/start"))
        assert len(replies) == 1
        assert requests == []
        replies.clear()
        await build_dispatcher(config, ask, unexpected_count).feed_update(
            bot, update(2, "  Привет!")
        )
        assert len(replies) > 1
        assert "".join(reply.text for reply in replies) == answer
        assert all(len(reply.text.encode("utf-16-le")) // 2 <= 4096 for reply in replies)
        assert all(reply.parse_mode is None and reply.chat_id == OWNER for reply in replies)
        # A rebuilt dispatcher targets the same stored conversation.
        await build_dispatcher(config, ask, unexpected_count).feed_update(
            bot, update(3, "Помнишь меня?")
        )

    assert [request.text for request in requests] == ["  Привет!", "Помнишь меня?"]
    assert {(request.user_id, request.conversation_id) for request in requests} == {
        ("internal-owner", "telegram:42")
    }
    assert len({UUID(request.task_id) for request in requests}) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["markdown", "rejected", "media", "html"])
async def test_dialog_sends_markdown_or_keeps_the_complete_plain_reply(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    answer = "## Заголовок\n\n**Жирный**, _курсив_ и `код`.\n\n```python\n" + "👍" * 2200 + "\n```"
    if mode == "media":
        answer += "\n\n![](https://example.test/photo.png)"
    if mode == "html":
        answer += '\n\n<img src="https://example.test/photo.png">'

    rich: list[SendRichMessage] = []
    plain: list[SendMessage] = []

    async def send(_bot: Bot, method: SendMessage | SendRichMessage) -> None:
        if isinstance(method, SendRichMessage):
            rich.append(method)
            if mode == "rejected":
                raise TelegramBadRequest(method, "can't parse rich text")
        else:
            plain.append(method)

    async def ask(request: AgentRequest) -> AgentResult:
        return AgentResult(request.task_id, AgentStatus.COMPLETED, answer)

    monkeypatch.setattr(Bot, "__call__", send)
    config = TelegramConfig(TOKEN, OWNER, "internal-owner")
    async with Bot(TOKEN) as bot:
        await build_dispatcher(config, ask, unexpected_count).feed_update(bot, update(1, "Привет"))

    if mode in ("markdown", "rejected"):
        assert len(rich) == 1
        assert rich[0].chat_id == OWNER
        assert rich[0].rich_message.markdown == answer
        assert rich[0].rich_message.skip_entity_detection
    else:
        assert rich == []
    if mode == "markdown":
        assert plain == []
    else:
        assert len(plain) > 1
        assert "".join(reply.text for reply in plain) == answer
        assert all(len(reply.text.encode("utf-16-le")) // 2 <= 4096 for reply in plain)
        assert all(reply.parse_mode is None for reply in plain)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "feedback"),
    [
        ("history_timeout", "Не удалось сохранить ответ"),
        ("history_conflict", "Не удалось сохранить ответ"),
        ("revision_conflict", "История изменилась во время ответа"),
        ("budget_exceeded", "Исчерпан бюджет"),
    ],
)
async def test_failed_turn_is_not_replayed(
    replies: list[SendMessage], failure: str, feedback: str
) -> None:
    calls = 0

    async def ask(request: AgentRequest) -> AgentResult:
        nonlocal calls
        calls += 1
        error = OperationError(failure, "private dependency detail")
        if failure == "history_timeout":
            raise HistoryStoreError(error)
        if failure in {"history_conflict", "revision_conflict"}:
            raise HistoryConflictError(error)
        return AgentResult(request.task_id, AgentStatus.FAILED, error=error)

    dispatcher: Dispatcher = build_dispatcher(
        TelegramConfig(TOKEN, OWNER, "owner"), ask, unexpected_count
    )
    async with Bot(TOKEN) as bot:
        await dispatcher.feed_update(bot, update(1, "Привет"))
    assert calls == 1
    assert len(replies) == 1
    assert feedback in replies[0].text
    assert "private dependency detail" not in replies[0].text


@pytest.mark.asyncio
async def test_queue_reads_current_dialogue_without_submitting_task(
    replies: list[SendMessage],
) -> None:
    ask = AsyncMock()
    describe_queue = AsyncMock(return_value="• 12345678 — ожидает")
    dispatcher = build_dispatcher(
        TelegramConfig(TOKEN, OWNER, "owner"), ask, unexpected_count, describe_queue=describe_queue
    )
    async with Bot(TOKEN) as bot:
        await dispatcher.feed_update(bot, update(1, "/queue"))
        await dispatcher.feed_update(bot, update(2, "/queue", sender=123))
    ask.assert_not_awaited()
    describe_queue.assert_awaited_once_with("owner", "telegram:42")
    assert [reply.text for reply in replies] == ["• 12345678 — ожидает"]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 12, None])
async def test_history_reads_current_dialogue_without_calling_agent(
    replies: list[SendMessage], count: int | None
) -> None:
    async def ask(_request: AgentRequest) -> AgentResult:
        pytest.fail("/history reached the agent")

    async def count_messages(user_id: str, conversation_id: str) -> int:
        assert (user_id, conversation_id) == ("internal-owner", "telegram:42")
        if count is None:
            raise HistoryStoreError(OperationError("unavailable", "private dependency detail"))
        return count

    dispatcher = build_dispatcher(
        TelegramConfig(TOKEN, OWNER, "internal-owner"), ask, count_messages
    )
    async with Bot(TOKEN) as bot:
        await dispatcher.feed_update(bot, update(1, "/history"))
        await dispatcher.feed_update(bot, update(2, "/history"))
    expected = (
        "Не удалось получить число сообщений в истории."
        if count is None
        else f"Сообщений в истории: {count}."
    )
    assert [reply.text for reply in replies] == [expected, expected]


def test_missing_owner_fails_closed_and_token_is_not_printed() -> None:
    env = {"ASSISTANT_TELEGRAM_BOT_TOKEN": TOKEN, "ASSISTANT_USER_ID": "owner"}
    with pytest.raises(ValueError, match="ASSISTANT_TELEGRAM_USER_ID") as exc:
        TelegramConfig.from_env(env)
    assert TOKEN not in str(exc.value)
    env["ASSISTANT_TELEGRAM_USER_ID"] = str(OWNER)
    assert TOKEN not in repr(TelegramConfig.from_env(env))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows uses ProactorEventLoop by default")
def test_bot_start_uses_windows_event_loop_compatible_with_psycopg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def serve(
        _config: TelegramConfig, _gateway: GatewayConfig, _memory: MemoryDatabaseConfig
    ) -> int:
        assert isinstance(asyncio.get_running_loop(), asyncio.SelectorEventLoop)
        return 0

    monkeypatch.setattr(telegram_bot, "_serve", serve)
    monkeypatch.setenv("ASSISTANT_TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("ASSISTANT_TELEGRAM_USER_ID", str(OWNER))
    monkeypatch.setenv("ASSISTANT_USER_ID", "owner")
    monkeypatch.setenv("ASSISTANT_LLM_ENDPOINT", "http://127.0.0.1:4000/v1/chat/completions")
    monkeypatch.setenv("ASSISTANT_LLM_MODEL", "assistant-default")
    monkeypatch.setenv("ASSISTANT_LLM_API_KEY", "sk-fake-gateway-key")
    monkeypatch.setenv("ASSISTANT_MEMORY_DATABASE_URL", "postgresql://test@localhost/test")
    assert telegram_bot.main() == 0
