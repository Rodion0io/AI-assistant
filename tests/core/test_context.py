"""Context invariants, independent of the Agent orchestration."""

import json
from dataclasses import asdict

import pytest

from assistant.core import Message, MessageRole, ToolCall
from assistant.core.context import ContextError, build_context, validate_history


def tool_history() -> tuple[Message, ...]:
    return (
        Message(MessageRole.USER, "question"),
        Message(
            MessageRole.ASSISTANT,
            tool_calls=(
                ToolCall("first", "read", '{"path":"a"}'),
                ToolCall("second", "read", '{"path":"b"}'),
            ),
        ),
        Message(MessageRole.TOOL, "a content", tool_call_id="first"),
        Message(MessageRole.TOOL, "b content", tool_call_id="second"),
        Message(MessageRole.ASSISTANT, "answer"),
    )


def test_coherent_history_including_previous_tool_round_is_preserved() -> None:
    history = tool_history()
    validate_history(history)
    new = (Message(MessageRole.USER, "next"),)
    context = build_context("instructions", history, new, 10_000)
    assert context == (Message(MessageRole.SYSTEM, "instructions"), *history, *new)
    assert len(history) == 5
    assert len(new) == 1


@pytest.mark.parametrize("case", ["orphan", "missing", "wrong_order", "duplicate", "interleaved"])
def test_invalid_tool_message_sequences(case: str) -> None:
    history = tool_history()
    if case == "orphan":
        invalid = history[2:]
    elif case == "missing":
        invalid = history[:3]
    elif case == "wrong_order":
        invalid = (*history[:2], history[3], history[2])
    elif case == "duplicate":
        invalid = history * 2
    else:
        invalid = (*history[:2], Message(MessageRole.USER, "interleaved"), *history[2:])
    with pytest.raises(ContextError) as error:
        validate_history(invalid)
    assert error.value.code == "invalid_history"


def test_context_budget_counts_serialized_metadata_as_well_as_text() -> None:
    history = tool_history()
    # The format is the documented budget unit, not the gateway token count.
    size = len(
        json.dumps(
            [asdict(message) for message in history], ensure_ascii=False, separators=(",", ":")
        )
    )
    assert build_context("", history, (), size) == history
    with pytest.raises(ContextError) as error:
        build_context("", history, (), size - 1)
    assert error.value.code == "context_limit"
    assert history == tool_history()


def test_runtime_invalid_history_role_is_rejected() -> None:
    message = Message(MessageRole.USER, "text")
    object.__setattr__(message, "role", "untrusted role")
    with pytest.raises(ContextError):
        validate_history((message,))
