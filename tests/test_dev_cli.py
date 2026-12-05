"""Development CLI tests with injected console/agent and MockTransport; no services."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import threading
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TextIO, cast

import httpx
import pytest

from assistant import dev_cli
from assistant.core import (
    AgentRequest,
    AgentResult,
    AgentStatus,
    HistoryConflictError,
    HistoryStore,
    HistoryStoreError,
    Message,
    MessageRole,
    OperationError,
    ToolCall,
    ToolContext,
    ToolExecutionError,
)
from assistant.core.llm import ChatCompletionsClient


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    attempts: list[str] = []

    def deny(*args: object, **kwargs: object) -> None:
        attempts.append("network")
        raise AssertionError("CLI tests must not use a real gateway")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    yield
    assert attempts == []


class ScriptedInput:
    def __init__(self, lines: Sequence[str | Exception]) -> None:
        self.lines = iter(lines)
        self.prompts: list[str] = []

    async def read(self, prompt: str) -> str:
        self.prompts.append(prompt)
        line = next(self.lines, EOFError())
        if isinstance(line, Exception):
            raise line
        return line


class RecordingAgent:
    def __init__(self) -> None:
        self.requests: list[AgentRequest] = []
        self.error: Exception | None = None
        self.result_error: OperationError | None = None
        self.status = AgentStatus.COMPLETED
        self.started = asyncio.Event()
        self.block = False
        self.cleaned = False

    async def run(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        self.started.set()
        try:
            if self.block:
                await asyncio.Event().wait()
            if self.error is not None:
                raise self.error
            return AgentResult(
                request.task_id,
                self.status,
                "reply: " + request.text if self.status == AgentStatus.COMPLETED else None,
                self.result_error,
            )
        finally:
            self.cleaned = True


def environment() -> dict[str, str]:
    return {
        "ASSISTANT_LLM_ENDPOINT": "https://gateway.invalid/v1/chat/completions",
        "ASSISTANT_LLM_MODEL": "test-model",
        "ASSISTANT_LLM_API_KEY": "secret-test-key",
    }


def test_configuration_requires_endpoint_model_and_hides_optional_key() -> None:
    with pytest.raises(ValueError) as error:
        dev_cli.DevelopmentConfig.from_environment({})
    assert "ASSISTANT_LLM_ENDPOINT" in str(error.value)
    assert "ASSISTANT_LLM_MODEL" in str(error.value)
    config = dev_cli.DevelopmentConfig.from_environment(environment())
    assert config.api_key == "secret-test-key" and config.api_key not in repr(config)
    env = environment()
    del env["ASSISTANT_LLM_API_KEY"]
    assert dev_cli.DevelopmentConfig.from_environment(env).api_key is None


@pytest.mark.asyncio
async def test_history_is_atomic_idempotent_and_isolated() -> None:
    store = dev_cli.DevelopmentHistoryStore()
    history: HistoryStore = store
    req = AgentRequest("task", "alice", "conversation", "hello")
    delta = (Message(MessageRole.USER, "hello"), Message(MessageRole.ASSISTANT, "answer"))
    result = AgentResult("task", AgentStatus.COMPLETED, "answer")
    await history.commit_run(req, delta, result)
    await history.commit_run(req, delta, result)
    assert await history.load_history("alice", "conversation") == delta
    assert await history.load_history("bob", "conversation") == ()
    assert await history.load_history("alice", "other-conversation") == ()
    assert await dev_cli.DevelopmentHistoryStore().load_history("alice", "conversation") == ()
    with pytest.raises(HistoryConflictError):
        await history.commit_run(req, delta, replace(result, text="changed"))
    with pytest.raises(HistoryConflictError):
        await history.commit_run(replace(req, user_id="bob"), delta, result)
    with pytest.raises(HistoryStoreError):
        await history.commit_run(replace(req, task_id="next"), (), result)
    assert await history.load_history("alice", "conversation") == delta


@pytest.mark.asyncio
async def test_history_rejects_unpaired_results_without_partial_changes() -> None:
    store = dev_cli.DevelopmentHistoryStore()
    req = AgentRequest("task", "alice", "conversation", "hello")
    result = AgentResult("task", AgentStatus.FAILED, error=OperationError("test", "Failed."))
    for delta in (
        (Message(MessageRole.TOOL, "orphan", tool_call_id="call"),),
        (Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("call", "demo_echo", "{}"),)),),
    ):
        with pytest.raises(HistoryStoreError):
            await store.commit_run(req, delta, result)
    assert await store.load_history("alice", "conversation") == ()
    await store.commit_run(req, (), result)
    assert await store.load_history("alice", "conversation") == ()


@pytest.mark.asyncio
async def test_demo_tool_is_pure_workspace_free_and_validates_direct_calls() -> None:
    tool = dev_cli.DemoEchoTool()
    context = ToolContext("task", "user", "conversation", "call")
    result = await tool.execute({"text": "hello"}, context)
    assert result.content == "hello" and result.tool_call_id == "call" and result.ok
    assert tool.workspace_binding is None
    for arguments in ({}, {"text": 1}, {"text": "x" * 1001}):
        with pytest.raises(ToolExecutionError):
            await tool.execute(arguments, context)


@pytest.mark.asyncio
async def test_session_keeps_identity_unique_tasks_skips_blank_and_exits_explicitly() -> None:
    agent = RecordingAgent()
    source = ScriptedInput([" ", "first", "second", "/exit", "must not run"])
    output: list[str] = []
    errors: list[str] = []
    code = await dev_cli.run_session(
        agent, read_line=source.read, write=output.append, write_error=errors.append
    )
    assert code == 0 and errors == []
    assert [req.text for req in agent.requests] == ["first", "second"]
    assert len({req.task_id for req in agent.requests}) == 2
    assert len({req.user_id for req in agent.requests}) == 1
    assert len({req.conversation_id for req in agent.requests}) == 1
    assert "Ассистент> reply: first" in output and "Ассистент> reply: second" in output


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["/quit", EOFError(), OSError("sensitive I/O details")])
async def test_input_endings_are_handled_without_running_agent(ending: str | Exception) -> None:
    agent = RecordingAgent()
    output: list[str] = []
    errors: list[str] = []
    code = await dev_cli.run_session(
        agent,
        read_line=ScriptedInput([ending]).read,
        write=output.append,
        write_error=errors.append,
    )
    assert code == (1 if isinstance(ending, OSError) else 0)
    assert agent.requests == []
    assert "sensitive I/O details" not in repr(errors)


@pytest.mark.asyncio
async def test_failed_result_does_not_retry_and_next_turn_can_be_entered() -> None:
    agent = RecordingAgent()
    agent.status = AgentStatus.FAILED
    agent.result_error = OperationError("rate_limit", "Gateway rate limit.", True)
    errors: list[str] = []
    assert (
        await dev_cli.run_session(
            agent,
            read_line=ScriptedInput(["request", "/exit"]).read,
            write=lambda _: None,
            write_error=errors.append,
        )
        == 0
    )
    assert len(agent.requests) == 1 and "rate_limit" in errors[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["history", "unexpected", "invalid"])
async def test_exception_handling_never_displays_raw_exception(failure: str) -> None:
    agent = RecordingAgent()
    if failure == "history":
        agent.error = HistoryStoreError(OperationError("history_unavailable", "sensitive details"))
    elif failure == "unexpected":
        agent.error = RuntimeError("sensitive details")
    else:
        agent.error = ValueError("sensitive details")
    errors: list[str] = []
    code = await dev_cli.run_session(
        agent,
        read_line=ScriptedInput(["request", "/exit"]).read,
        write=lambda _: None,
        write_error=errors.append,
    )
    assert code == (0 if failure == "invalid" else 1)
    assert "sensitive details" not in repr(errors) and len(agent.requests) == 1


@pytest.mark.asyncio
async def test_session_propagates_cancellation_without_starting_another_turn() -> None:
    agent = RecordingAgent()
    agent.block = True
    task = asyncio.create_task(
        dev_cli.run_session(
            agent,
            read_line=ScriptedInput(["request", "next"]).read,
            write=lambda _: None,
            write_error=lambda _: None,
        )
    )
    await asyncio.wait_for(agent.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert agent.cleaned and len(agent.requests) == 1


@pytest.mark.asyncio
async def test_terminal_reader_handles_lines_eof_and_close() -> None:
    source, output = io.StringIO("hello\nworld\n"), io.StringIO()
    reader = dev_cli._TerminalInput(source, output)
    try:
        assert await reader.read("> ") == "hello"
        assert await reader.read("> ") == "world"
        with pytest.raises(EOFError):
            await reader.read("> ")
    finally:
        reader.close()
    assert not source.closed and not output.closed
    with pytest.raises(EOFError):
        await reader.read("> ")


@pytest.mark.asyncio
async def test_waiting_for_terminal_does_not_block_loop_or_cancellation() -> None:
    entered, release = threading.Event(), threading.Event()

    class BlockingInput:
        def readline(self, size: int = -1) -> str:
            entered.set()
            release.wait(timeout=1)
            return "hello\n"

    reader = dev_cli._TerminalInput(cast("TextIO", BlockingInput()), io.StringIO())
    task = asyncio.create_task(reader.read("> "))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        heartbeat = asyncio.Event()
        asyncio.get_running_loop().call_soon(heartbeat.set)
        await asyncio.wait_for(heartbeat.wait(), 0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        reader.close()
        assert reader._thread.daemon
    finally:
        reader.close()
        release.set()
        await asyncio.to_thread(reader._thread.join, 1)
    assert not reader._thread.is_alive()


@pytest.mark.asyncio
async def test_missing_or_invalid_config_prints_no_secret_and_does_not_read_input() -> None:
    source = ScriptedInput(["must not read"])
    errors: list[str] = []
    assert await dev_cli.async_main({}, read_line=source.read, write_error=errors.append) == 2
    bad = environment()
    bad["ASSISTANT_LLM_ENDPOINT"] = "https://secret-test-key@gateway.invalid/chat"
    assert await dev_cli.async_main(bad, read_line=source.read, write_error=errors.append) == 2
    assert source.prompts == [] and "secret-test-key" not in repr(errors)


@pytest.mark.asyncio
async def test_assembly_real_core_two_turns_tool_call_history_and_http_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []
    clients: list[ChatCompletionsClient] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "test-model" and payload["stream"] is False
        assert [item["function"]["name"] for item in payload["tools"]] == ["demo_echo"]
        message: dict[str, object] = {"role": "assistant", "content": "first answer"}
        reason = "stop"
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call",
                        "type": "function",
                        "function": {
                            "name": "demo_echo",
                            "arguments": '{"text":"demo"}',
                        },
                    },
                ],
            }
            reason = "tool_calls"
        elif len(requests) == 2:
            assert payload["messages"][-1]["role"] == "tool"
            assert json.loads(payload["messages"][-1]["content"])["content"] == "demo"
        else:
            assert [item["role"] for item in payload["messages"]] == [
                "system",
                "user",
                "assistant",
                "tool",
                "assistant",
                "user",
            ]
            assert payload["messages"][1]["content"] == "first"
            assert payload["messages"][-1]["content"] == "second"
            message["content"] = "second answer"
        return httpx.Response(
            200, json={"choices": [{"finish_reason": reason, "message": message}]}
        )

    def factory(*, endpoint: str, model: str, api_key: str | None) -> ChatCompletionsClient:
        client = ChatCompletionsClient(
            endpoint=endpoint, model=model, api_key=api_key, transport=httpx.MockTransport(handle)
        )
        clients.append(client)
        return client

    monkeypatch.setattr(dev_cli, "ChatCompletionsClient", factory)
    output: list[str] = []
    errors: list[str] = []
    source = ScriptedInput(["first", "second", "/exit"])
    assert (
        await dev_cli.async_main(
            environment(), read_line=source.read, write=output.append, write_error=errors.append
        )
        == 0
    )
    assert len(requests) == 3 and errors == []
    assert "Ассистент> first answer" in output and "Ассистент> second answer" in output
    assert clients[0].is_closed and "secret-test-key" not in repr(output)


@pytest.mark.asyncio
async def test_cancellation_of_cli_closes_http_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    entered = asyncio.Event()
    clients: list[ChatCompletionsClient] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    def factory(*, endpoint: str, model: str, api_key: str | None) -> ChatCompletionsClient:
        client = ChatCompletionsClient(
            endpoint=endpoint, model=model, api_key=api_key, transport=httpx.MockTransport(handle)
        )
        clients.append(client)
        return client

    monkeypatch.setattr(dev_cli, "ChatCompletionsClient", factory)
    task = asyncio.create_task(
        dev_cli.async_main(
            environment(),
            read_line=ScriptedInput(["request"]).read,
            write=lambda _: None,
            write_error=lambda _: None,
        )
    )
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert clients[0].is_closed


def test_main_reports_interruption_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from collections.abc import Coroutine

    def interrupt(coroutine: Coroutine[object, object, int]) -> int:
        coroutine.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio, "run", interrupt)
    assert dev_cli.main() == 130
    assert "Сеанс прерван" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_model_output_is_not_interpreted_as_terminal_control() -> None:
    output: list[str] = []
    agent = RecordingAgent()
    await dev_cli.run_session(
        agent,
        read_line=ScriptedInput(["\x1b[31mred", "/exit"]).read,
        write=output.append,
        write_error=lambda _: None,
    )
    assert "\x1b" not in "".join(output)
    assert "\\x1b" in "".join(output)


@pytest.mark.asyncio
async def test_error_output_also_escapes_terminal_controls() -> None:
    agent = RecordingAgent()
    agent.status = AgentStatus.FAILED
    agent.result_error = OperationError("test", "\x1b[31merror")
    errors: list[str] = []
    await dev_cli.run_session(
        agent,
        read_line=ScriptedInput(["request", "/exit"]).read,
        write=lambda _: None,
        write_error=errors.append,
    )
    assert "\x1b" not in "".join(errors)
    assert "\\x1b" in "".join(errors)
