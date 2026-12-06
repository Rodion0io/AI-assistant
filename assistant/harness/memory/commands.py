"""Explicit owner commands for saving and listing remembered preferences."""

import re

from assistant.core import AgentRequest

from .long_term import LongTermMemory, MemoryKind, MemoryStoreError

_REMEMBER = re.compile(r"^\s*запомни\b[\s,:-]*(.*)$", re.IGNORECASE | re.DOTALL)
_LIKES = re.compile(r"\s*что я люблю[?!.]*\s*", re.IGNORECASE)
_LIKES_ENGLISH = re.compile(r"\s*what do i like[?!.]*\s*", re.IGNORECASE)
_PREFERENCE = re.compile(r"^я\s+люблю\b", re.IGNORECASE)


async def memory_command(memory: LongTermMemory, request: AgentRequest) -> str | None:
    remember = _REMEMBER.fullmatch(request.text)
    try:
        if remember:
            content = remember[1].strip()
            if not content:
                return "Напишите после «Запомни», что нужно сохранить."
            kind = MemoryKind.PREFERENCE if _PREFERENCE.match(content) else MemoryKind.FACT
            await memory.save(
                request.user_id,
                content,
                kind=kind,
                source_conversation_id=request.conversation_id,
                source_task_id=request.task_id,
            )
            return f"Запомнил: {content}"
        english = _LIKES_ENGLISH.fullmatch(request.text)
        if english or _LIKES.fullmatch(request.text):
            entries = await memory.list_recent(request.user_id, kinds=(MemoryKind.PREFERENCE,))
            if entries:
                heading = "Saved preferences:" if english else "Сохранённые предпочтения:"
                return heading + "\n" + "\n".join(f"• {entry.content}" for entry in entries)
    except ValueError:
        return "Сократите текст, который хотите запомнить."
    except MemoryStoreError:
        return "Долговременная память сейчас недоступна."
    return None
