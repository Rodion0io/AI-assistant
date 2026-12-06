"""Identity of the local owner's shared Telegram and CLI dialogue."""

import os
from collections.abc import Mapping

from assistant.core import ContextConfig


def shared_dialog_context() -> ContextConfig:
    raw_window = os.environ.get("ASSISTANT_CONTEXT_WINDOW_TOKENS", "32768")
    try:
        return ContextConfig(
            context_window_tokens=int(raw_window),
            response_tokens=1_024,
            summary_tokens=1_536,
        )
    except ValueError:
        raise ValueError("Укажите допустимое окно в ASSISTANT_CONTEXT_WINDOW_TOKENS.") from None


def telegram_owner(env: Mapping[str, str]) -> tuple[int, str]:
    raw_id = env.get("ASSISTANT_TELEGRAM_USER_ID", "").strip()
    if not raw_id.isascii() or not raw_id.isdecimal() or len(raw_id) > 16:
        raise ValueError("Укажите числовой Telegram ID в ASSISTANT_TELEGRAM_USER_ID.")
    owner_id = int(raw_id)
    if not 0 < owner_id < 2**52:
        raise ValueError("ASSISTANT_TELEGRAM_USER_ID вне диапазона Telegram ID.")
    user_id = env.get("ASSISTANT_USER_ID", "").strip()
    if not user_id:
        raise ValueError("Укажите внутренний ID владельца в ASSISTANT_USER_ID.")
    return owner_id, user_id


def telegram_conversation_id(owner_id: int) -> str:
    return f"telegram:{owner_id}"
