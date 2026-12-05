"""Offline targeted tests for budgeting, compaction and the extended storage contract."""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace

import httpx
import pytest
import tiktoken

from assistant.core import (
    AgentConfig,
    AgentRequest,
    AgentResult,
    AgentStatus,
    ContextConfig,
    ContextSummary,
    FinishReason,
    HistoryConflictError,
    HistoryStoreError,
    LLMError,
    LLMResponse,
    Message,
    MessageRole,
    OperationError,
    TokenEstimate,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from assistant.core.agent import CoreAgent
from assistant.core.context import (
    ContextError,
    build_context,
    tool_result_message,
    validate_history,
)
from assistant.core.context_management import (
    ApproximateTokenCounter,
    TiktokenTokenCounter,
    canonical_messages,
    compaction_boundaries,
    source_checksum,
    validate_summary,
)
from assistant.core.instructions.agents import WorkspaceInstruction
from assistant.core.llm import ChatCompletionsClient
from assistant.core.tools import ToolRegistry
from tests.core.fakes import (
    FakeCompactingHistoryStore,
    FakeEventSink,
    FakeTool,
    ScriptedLLMClient,
)

REQUEST = AgentRequest("task", "user", "chat", "current request")
KEY = ("user", "chat")


def text(content: str = "done") -> LLMResponse:
    return LLMResponse(
        Message(MessageRole.ASSISTANT, content), FinishReason.STOP, TokenUsage(10, 5, 15)
    )


def old_history(turns: int = 4) -> tuple[Message, ...]:
    return tuple(
        m
        for i in range(turns)
        for m in (
            Message(MessageRole.USER, f"goal {i} " + "old " * 90),
            Message(MessageRole.ASSISTANT, f"decision {i} " + "result " * 70),
        )
    )


class SizeCounter:
    """Deterministic character-sized test tokens, not a production tokenizer."""

    def count(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition], *, model: str
    ) -> TokenEstimate:
        return TokenEstimate(
            sum(len(m.content or "") + 10 for m in messages)
            + len(json.dumps([t.input_schema for t in tools])),
            "test:characters",
        )


class BudgetLLM(ScriptedLLMClient):
    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        super().__init__(responses)
        self.limits: list[int] = []
        self.delay = 0.0
        self.error: LLMError | None = None
        self.entered = asyncio.Event()

    async def complete_with_budget(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int,
    ) -> LLMResponse:
        self.limits.append(max_output_tokens)
        self.entered.set()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return await self.complete(messages, tools, model=model)


def setup_agent(
    responses: Sequence[LLMResponse],
    *,
    history: tuple[Message, ...] | None = None,
    budget: int = 3000,
    **kwargs: object,
) -> tuple[CoreAgent, FakeCompactingHistoryStore, BudgetLLM]:
    store = FakeCompactingHistoryStore()
    store.histories[KEY] = history if history is not None else old_history()
    llm = BudgetLLM(responses)
    config = AgentConfig(
        "test", context=ContextConfig(budget, 100, summary_tokens=100, safety_tokens=0)
    )
    # Tests pass configuration changes through an explicit allowlisted dataclass operation.
    if kwargs:
        config = replace(config, **kwargs)  # type: ignore[arg-type]
    return (
        CoreAgent(config=config, llm_client=llm, history_store=store, token_counter=SizeCounter()),
        store,
        llm,
    )


def test_configuration_and_all_representation_parts() -> None:
    config = ContextConfig(1000, 100, summary_tokens=100, safety_tokens=20)
    assert config.input_budget == 880
    assert config.compaction_threshold == 0.8
    for kwargs in (
        {"context_window_tokens": 0},
        {"response_tokens": True},
        {"compaction_threshold": 1.1},
        {"max_compaction_attempts": 0},
    ):
        with pytest.raises(ValueError):
            replace(config, **kwargs)
    counter = ApproximateTokenCounter()
    messages = (Message(MessageRole.USER, "hello"),)
    base = counter.count(messages, (), model="unknown")
    tool = ToolDefinition("echo", "desc", {"type": "object"})
    assert counter.count(messages, (tool,), model="unknown").tokens > base.tokens
    call = Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("id", "echo", "{}"),))
    assert counter.count((*messages, call), (), model="unknown").tokens > base.tokens
    assert base.method.startswith("approximate:")


def test_tiktoken_offline_encoding_and_explicit_fallback() -> None:
    # Pure in-memory byte vocabulary: get_encoding() would be permitted to fetch a vocabulary.
    encoding = tiktoken.Encoding(
        name="test-bytes",
        pat_str=r"[\s\S]",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    counter = TiktokenTokenCounter(encoding, compatible_models=("known",))
    messages = (Message(MessageRole.USER, "Привет <|endoftext|>"),)
    known = counter.count(messages, (), model="known")
    assert known.method.startswith("tokenizer-estimate:")
    assert known.tokens == len(canonical_messages(messages)) + len(b"[]") + 16
    assert counter.count(messages, (), model="other").method.startswith("approximate:")


def test_checksum_and_summary_scope_range_validation() -> None:
    assert source_checksum((Message(MessageRole.USER, "goal"),)) == (
        "40e36231aaff04480c55303e0fe8fbe3510a30932362b6c71502cde5a9e4813e"
    )
    history = old_history()
    summary = ContextSummary("user", "chat", 2, source_checksum(history[:2]), "summary")
    validate_summary(summary, REQUEST, history)
    assert source_checksum(list(history)) == source_checksum(history)
    assert source_checksum(history) != source_checksum(history[:-1])
    for invalid in (
        replace(summary, user_id="other"),
        replace(summary, conversation_id="other"),
        replace(summary, end=3),
        replace(summary, source_checksum="0" * 64),
    ):
        with pytest.raises(ContextError):
            validate_summary(invalid, REQUEST, history)
    assert compaction_boundaries(history, 0, 1) == [2, 4, 6]


@pytest.mark.asyncio
async def test_compaction_preserves_originals_and_persists_separate_summary() -> None:
    agent, store, llm = setup_agent([text("Goals and decisions."), text()])
    original = store.histories[KEY]
    result = await agent.run(REQUEST)
    assert result.status == AgentStatus.COMPLETED
    assert len(llm.requests) == 2
    assert llm.requests[0][1] == ()
    assert store.histories[KEY][: len(original)] == original
    assert store.summaries[KEY].end == 4  # Largest fitting summarization chunk.
    assert all("history_summary" not in (m.content or "") for m in store.histories[KEY])
    assert any("current request" == m.content for m in llm.requests[-1][0])
    validate_history(store.histories[KEY])


@pytest.mark.asyncio
async def test_reuse_then_repeated_compaction() -> None:
    agent, store, _ = setup_agent([text("first summary"), text()])
    await agent.run(REQUEST)
    first = store.summaries[KEY]
    # Reuse in another run with a large budget, without a summarization call.
    llm = BudgetLLM([text()])
    cfg = AgentConfig("test", context=ContextConfig(12000, 100, summary_tokens=100))
    await CoreAgent(
        config=cfg, llm_client=llm, history_store=store, token_counter=SizeCounter()
    ).run(replace(REQUEST, task_id="second"))
    assert len(llm.requests) == 1
    assert "first summary" in str(llm.requests[0])
    assert store.summaries[KEY] == first
    # Append completed turns then compact again, including the previous summary as data.
    store.histories[KEY] += old_history(3)
    llm2 = BudgetLLM([text("combined summary")] * 4 + [text()])
    cfg2 = replace(cfg, context=ContextConfig(3000, 100, summary_tokens=100, safety_tokens=0))
    result = await CoreAgent(
        config=cfg2, llm_client=llm2, history_store=store, token_counter=SizeCounter()
    ).run(replace(REQUEST, task_id="third"))
    assert result.status == AgentStatus.COMPLETED
    assert "first summary" in str(llm2.requests[0])
    assert store.summaries[KEY].end > first.end


@pytest.mark.asyncio
async def test_threshold_soft_when_no_eligible_history() -> None:
    agent, _, llm = setup_agent([text()], history=(), budget=500)
    # 82% of input budget, no history to compress; still a valid main request.
    result = await agent.run(replace(REQUEST, text="x" * 320))
    assert result.status == AgentStatus.COMPLETED
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_protected_context_too_large_no_llm() -> None:
    agent, store, llm = setup_agent([text()], history=(), budget=500)
    result = await agent.run(replace(REQUEST, text="x" * 1000))
    assert result.error and result.error.code == "protected_context_limit"
    assert not llm.requests
    assert store.histories[KEY][-1].content == "x" * 1000


@pytest.mark.asyncio
async def test_no_progress_preserves_history_and_no_infinite_loop() -> None:
    agent, store, llm = setup_agent([text("x" * 8000)])
    original = store.histories[KEY]
    result = await agent.run(REQUEST)
    assert result.error and result.error.code == "context_limit"
    assert len(llm.requests) == 1
    assert KEY not in store.summaries
    assert store.histories[KEY][: len(original)] == original


@pytest.mark.asyncio
async def test_reserves_main_iteration() -> None:
    agent, _, llm = setup_agent([text()], max_iterations=1)
    result = await agent.run(REQUEST)
    assert result.error and result.error.code == "iteration_limit"
    assert not llm.requests


@pytest.mark.asyncio
async def test_summarization_error_and_timeout_keep_originals() -> None:
    for timeout in (False, True):
        agent, store, llm = setup_agent([text()], llm_timeout_s=0.01)
        if timeout:
            llm.delay = 0.1
        else:
            llm.error = LLMError(OperationError("llm_unavailable", "Unavailable."))
        original = store.histories[KEY]
        result = await agent.run(REQUEST)
        assert result.error and result.error.code == "compaction_failed"
        assert store.histories[KEY][: len(original)] == original
        assert KEY not in store.summaries


@pytest.mark.asyncio
async def test_cancellation_and_deadline_save_original_current_request() -> None:
    agent, store, llm = setup_agent([text()])
    llm.delay = 10
    task = asyncio.create_task(agent.run(REQUEST))
    await llm.entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.commits[REQUEST.task_id][2].status == AgentStatus.CANCELLED
    assert store.histories[KEY][-1].content == REQUEST.text
    agent2, store2, llm2 = setup_agent([text()], run_timeout_s=0.01)
    llm2.delay = 10
    result = await agent2.run(REQUEST)
    assert result.error and result.error.code == "run_timeout"
    assert REQUEST.task_id in store2.compacted_commits


@pytest.mark.asyncio
async def test_atomic_commit_idempotency_and_revision_conflicts() -> None:
    store = FakeCompactingHistoryStore()
    messages = (Message(MessageRole.USER, "goal"), Message(MessageRole.ASSISTANT, "answer"))
    result = AgentResult("task", AgentStatus.COMPLETED, "answer")
    summary = ContextSummary("user", "chat", 2, source_checksum(messages), "summary")
    await store.commit_compacted_run(
        REQUEST, messages, result, expected_revision="0", summary_update=summary
    )
    await store.commit_compacted_run(
        REQUEST, messages, result, expected_revision="0", summary_update=summary
    )
    assert store.histories[KEY] == messages
    assert store.revisions[KEY] == 1
    for request, change in (
        (REQUEST, replace(summary, content="different")),
        (replace(REQUEST, task_id="new"), summary),
    ):
        with pytest.raises(HistoryConflictError):
            await store.commit_compacted_run(
                request,
                messages,
                replace(result, task_id=request.task_id),
                expected_revision="0",
                summary_update=change,
            )
    assert store.summaries[KEY] == summary


@pytest.mark.asyncio
async def test_save_failure_does_not_publish_candidate() -> None:
    agent, store, _ = setup_agent([text("summary"), text()])
    original = store.histories[KEY]
    store.fail_commit = True
    with pytest.raises(HistoryStoreError):
        await agent.run(REQUEST)
    assert store.histories[KEY] == original
    assert KEY not in store.summaries


def test_active_skills_projected_once_and_tool_packets_preserved() -> None:
    from assistant.core import ToolResult

    payload = json.dumps(
        {
            "name": "skill",
            "source_path": "skills/skill/SKILL.md",
            "content": "UNIQUE ACTIVE BODY",
            "trust": "untrusted_skill",
        }
    )
    call = Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("a", "load_skill", "{}"),))
    result = tool_result_message(ToolResult("a", True, payload))
    context = build_context(
        "system",
        (),
        (Message(MessageRole.USER, "goal"), call, result),
        100000,
        active_skills=(payload,),
    )
    assert str(context).count("UNIQUE ACTIVE BODY") == 1
    validate_history(context)
    assert result.content and "UNIQUE ACTIVE BODY" in result.content
    workspace = (WorkspaceInstruction("AGENTS.md", ".", "PROJECT RULE"),)
    context2 = build_context(
        "SYSTEM RULE", (), (), 100000, workspace_instructions=workspace, active_skills=(payload,)
    )
    assert "PROJECT RULE" in str(context2) and "UNIQUE ACTIVE BODY" in str(context2)
    assert "PROJECT RULE" not in (context2[0].content or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
async def test_budgeted_http_output_field(field: str) -> None:
    captured: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ]
            },
        )

    async with ChatCompletionsClient(
        endpoint="https://gateway.test/chat/completions",
        transport=httpx.MockTransport(handler),
        output_limit_field=field,
    ) as client:
        await client.complete_with_budget(
            (Message(MessageRole.USER, "hello"),), (), model="test", max_output_tokens=42
        )
    assert captured[0][field] == 42
    assert len(captured) == 1


@pytest.mark.asyncio
async def test_gateway_context_limit_forces_compaction_but_never_loops() -> None:
    class RejectOnce(BudgetLLM):
        async def complete_with_budget(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolDefinition],
            *,
            model: str,
            max_output_tokens: int,
        ) -> LLMResponse:
            if not self.limits:
                self.limits.append(max_output_tokens)
                raise LLMError(OperationError("context_limit", "Rejected by gateway."))
            return await super().complete_with_budget(
                messages, tools, model=model, max_output_tokens=max_output_tokens
            )

    store = FakeCompactingHistoryStore()
    store.histories[KEY] = old_history(2)
    llm = RejectOnce([text("compact"), text()])
    cfg = AgentConfig("test", context=ContextConfig(12000, 100, summary_tokens=100))
    result = await CoreAgent(
        config=cfg, llm_client=llm, history_store=store, token_counter=SizeCounter()
    ).run(REQUEST)
    assert result.status == AgentStatus.COMPLETED
    assert len(llm.limits) == 3
    assert store.summaries[KEY].end == 2

    class RejectAlways(BudgetLLM):
        async def complete_with_budget(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolDefinition],
            *,
            model: str,
            max_output_tokens: int,
        ) -> LLMResponse:
            self.limits.append(max_output_tokens)
            raise LLMError(OperationError("context_limit", "Rejected by gateway."))

    reject = RejectAlways([text()])
    result = await CoreAgent(
        config=cfg, llm_client=reject, history_store=store, token_counter=SizeCounter()
    ).run(replace(REQUEST, task_id="reject"))
    assert result.status == AgentStatus.FAILED
    assert len(reject.limits) == 2  # main then one failed forced compaction; no retries.


@pytest.mark.asyncio
async def test_invalid_summary_response_and_attempt_limit() -> None:
    invalid = LLMResponse(
        Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("sum", "echo", "{}"),)),
        FinishReason.TOOL_CALLS,
    )
    agent, store, llm = setup_agent([invalid])
    result = await agent.run(REQUEST)
    assert result.error and result.error.code == "compaction_failed"
    assert KEY not in store.summaries
    assert len(llm.requests) == 1
    agent, store, llm = setup_agent(
        [text("short")],
        budget=2000,
        context=ContextConfig(
            2000, 100, summary_tokens=100, safety_tokens=0, max_compaction_attempts=1
        ),
    )
    result = await agent.run(REQUEST)
    assert result.error and result.error.code == "context_limit"
    assert len(llm.requests) == 1
    # An applicable improving partial prefix may be retained, never original messages deleted.
    assert store.histories[KEY][:8] == old_history()


@pytest.mark.asyncio
async def test_tool_packets_never_split_or_reexecuted_and_usage_includes_compaction() -> None:
    from tests.core.test_context import tool_history

    store = FakeCompactingHistoryStore()
    store.histories[KEY] = tool_history() + old_history(3)
    tool = FakeTool()
    registry = ToolRegistry()
    registry.register(tool)
    calls = LLMResponse(
        Message(MessageRole.ASSISTANT, tool_calls=(ToolCall("new", "echo", '{"text":"result"}'),)),
        FinishReason.TOOL_CALLS,
        TokenUsage(10, 5, 15),
    )
    llm = BudgetLLM([text("old goals and outcomes"), calls, text()])
    events = FakeEventSink()
    config = AgentConfig(
        "test",
        instructions="TRUSTED SYSTEM",
        allowed_tool_names=("echo",),
        context=ContextConfig(3300, 100, summary_tokens=100, safety_tokens=0),
    )
    agent = CoreAgent(
        config=config,
        llm_client=llm,
        history_store=store,
        tool_registry=registry,
        token_counter=SizeCounter(),
        event_sink=events,
    )
    result = await agent.run(REQUEST)
    assert result.status == AgentStatus.COMPLETED
    assert len(tool.calls) == 1
    for messages, _, _ in llm.requests:
        validate_history(messages)
    assert any("TRUSTED SYSTEM" in (m.content or "") for m in llm.requests[-1][0])
    validate_history(store.histories[KEY])
    usage_events = [e for e in events.events if e.kind.value == "llm.completed"]
    assert len(usage_events) == len(llm.requests)
    total = 0
    for event in usage_events:
        usage = event.payload["usage"]
        assert isinstance(usage, dict)
        tokens = usage["total_tokens"]
        assert isinstance(tokens, int)
        total += tokens
    assert total == 45
    main_events = [e for e in events.events if e.payload.get("purpose") == "response"]
    assert len(main_events) == 2
    assert all(e.payload["counting_method"] == "test:characters" for e in main_events)


@pytest.mark.asyncio
async def test_parallel_runs_do_not_share_summary_or_current_messages() -> None:
    store = FakeCompactingHistoryStore()
    store.histories[KEY] = old_history()

    class IndependentLLM(BudgetLLM):
        async def complete_with_budget(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolDefinition],
            *,
            model: str,
            max_output_tokens: int,
        ) -> LLMResponse:
            self.limits.append(max_output_tokens)
            if (messages[0].content or "").startswith("Summarize"):
                return text("summary")
            return text(messages[-1].content or "ok")

    llm = IndependentLLM([text()])
    cfg = AgentConfig("test", context=ContextConfig(3000, 100, summary_tokens=100, safety_tokens=0))
    agent = CoreAgent(config=cfg, llm_client=llm, history_store=store, token_counter=SizeCounter())
    first, second = await asyncio.gather(
        agent.run(REQUEST),
        agent.run(AgentRequest("other", "other-user", "other-chat", "OTHER QUERY")),
    )
    assert first.text == REQUEST.text and second.text == "OTHER QUERY"
    assert ("other-user", "other-chat") not in store.summaries


@pytest.mark.asyncio
async def test_conflict_after_snapshot_does_not_publish_candidate() -> None:
    agent, store, llm = setup_agent([text("short"), text()])
    original_complete = llm.complete_with_budget

    async def concurrent_change(
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        model: str,
        max_output_tokens: int,
    ) -> LLMResponse:
        store.revisions[KEY] = 9
        return await original_complete(
            messages, tools, model=model, max_output_tokens=max_output_tokens
        )

    llm.complete_with_budget = concurrent_change  # type: ignore[method-assign]
    with pytest.raises(HistoryConflictError):
        await agent.run(REQUEST)
    assert KEY not in store.summaries
    assert store.histories[KEY] == old_history()


@pytest.mark.asyncio
async def test_previous_summary_survives_failed_summarization_and_invalid_snapshot() -> None:
    agent, store, llm = setup_agent([text()])
    previous = ContextSummary("user", "chat", 2, source_checksum(store.histories[KEY][:2]), "prior")
    store.summaries[KEY] = previous
    llm.error = LLMError(OperationError("llm_unavailable", "Unavailable."))
    await agent.run(REQUEST)
    assert store.summaries[KEY] == previous
    # Wrong owner/checksum must fail before any model request, not silently use the summary.
    other = replace(previous, conversation_id="another-chat")
    store.summaries[KEY] = other
    llm2 = BudgetLLM([text()])
    agent2 = CoreAgent(
        config=agent._config, llm_client=llm2, history_store=store, token_counter=SizeCounter()
    )
    result = await agent2.run(replace(REQUEST, task_id="invalid"))
    assert result.error and result.error.code == "invalid_summary"
    assert not llm2.requests


@pytest.mark.asyncio
async def test_real_skills_and_agents_survive_compaction_without_duplicate_body() -> None:
    from assistant.core.instructions.agents import AgentsLoader
    from assistant.core.instructions.skills import LoadSkillTool, SkillsCatalog
    from tests.core.test_skills import REQUEST as skill_request
    from tests.core.test_skills import SkillWorkspace, calls, document, load

    workspace = SkillWorkspace()
    workspace.files["AGENTS.md"] = "PROJECT SAFETY CONSTRAINT"
    source = document(body="ACTIVE UNIQUE SKILL BODY")
    workspace.files["skills/demo/SKILL.md"] = source
    catalog = SkillsCatalog(workspace, ("skills",))
    registry = ToolRegistry()
    registry.register(LoadSkillTool(catalog))
    store = FakeCompactingHistoryStore()
    key = (skill_request.user_id, skill_request.conversation_id)
    store.histories[key] = old_history(10)
    llm = BudgetLLM([text("old goals"), calls(load()), text()])
    config = AgentConfig(
        "test",
        instructions="TRUSTED SYSTEM RULE",
        allowed_tool_names=("load_skill",),
        context=ContextConfig(12000, 100, summary_tokens=100, safety_tokens=0),
    )
    result = await CoreAgent(
        config=config,
        llm_client=llm,
        history_store=store,
        tool_registry=registry,
        token_counter=SizeCounter(),
        skills_catalog=catalog,
        instructions_loader=AgentsLoader(workspace),
    ).run(skill_request)
    assert result.status == AgentStatus.COMPLETED
    final_context = llm.requests[-1][0]
    assert str(final_context).count("ACTIVE UNIQUE SKILL BODY") == 1
    assert "PROJECT SAFETY CONSTRAINT" in str(final_context)
    assert "TRUSTED SYSTEM RULE" in (final_context[0].content or "")
    validate_history(final_context)
    assert len(catalog.active_instructions()) == 1
    catalog.invalidate("skills/demo/SKILL.md")
    assert not catalog.active_instructions()
    assert "ACTIVE UNIQUE SKILL BODY" in str(store.histories[key])


@pytest.mark.asyncio
async def test_soft_threshold_failed_compaction_can_continue_under_hard_budget() -> None:
    agent, store, llm = setup_agent([text("x" * 8000), text()], budget=4000)
    result = await agent.run(REQUEST)
    assert result.status == AgentStatus.COMPLETED
    assert len(llm.requests) == 2
    assert KEY not in store.summaries


@pytest.mark.asyncio
async def test_cancel_after_atomic_publish_retries_identical_payload_before_revision_check() -> (
    None
):
    class PublishThenWait(FakeCompactingHistoryStore):
        def __init__(self) -> None:
            super().__init__()
            self.published = asyncio.Event()
            self.attempts = 0

        async def commit_compacted_run(
            self,
            request: AgentRequest,
            messages: Sequence[Message],
            result: AgentResult,
            *,
            expected_revision: str,
            summary_update: ContextSummary | None,
        ) -> None:
            self.attempts += 1
            await super().commit_compacted_run(
                request,
                messages,
                result,
                expected_revision=expected_revision,
                summary_update=summary_update,
            )
            if self.attempts == 1:
                self.published.set()
                await asyncio.Event().wait()

    store = PublishThenWait()
    store.histories[KEY] = old_history()
    llm = BudgetLLM([text("compact"), text()])
    cfg = AgentConfig("test", context=ContextConfig(3000, 100, summary_tokens=100, safety_tokens=0))
    agent = CoreAgent(config=cfg, llm_client=llm, history_store=store, token_counter=SizeCounter())
    task = asyncio.create_task(agent.run(REQUEST))
    await store.published.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.attempts == 2
    assert store.revisions[KEY] == 1
    assert len(store.histories[KEY]) == 10
    assert store.commits[REQUEST.task_id][2].status == AgentStatus.COMPLETED
    assert store.summaries[KEY].content == "compact"


@pytest.mark.asyncio
async def test_tool_schema_is_part_of_protected_budget() -> None:
    tool = FakeTool()
    tool.schema["description"] = "large schema " * 1000
    registry = ToolRegistry()
    registry.register(tool)
    store = FakeCompactingHistoryStore()
    llm = BudgetLLM([text()])
    cfg = AgentConfig(
        "test", allowed_tool_names=("echo",), context=ContextConfig(2000, 100, summary_tokens=100)
    )
    result = await CoreAgent(
        config=cfg,
        llm_client=llm,
        history_store=store,
        tool_registry=registry,
        token_counter=SizeCounter(),
    ).run(REQUEST)
    assert result.error and result.error.code == "protected_context_limit"
    assert not llm.requests and not tool.calls


@pytest.mark.asyncio
async def test_summary_consumes_iteration_and_last_main_cannot_start_tools() -> None:
    calls = LLMResponse(
        Message(
            MessageRole.ASSISTANT,
            tool_calls=(ToolCall("last", "echo", '{"text":"do not execute"}'),),
        ),
        FinishReason.TOOL_CALLS,
    )
    tool = FakeTool()
    registry = ToolRegistry()
    registry.register(tool)
    store = FakeCompactingHistoryStore()
    store.histories[KEY] = old_history()
    llm = BudgetLLM([text("compact"), calls])
    cfg = AgentConfig(
        "test",
        max_iterations=2,
        allowed_tool_names=("echo",),
        context=ContextConfig(3000, 100, summary_tokens=100, safety_tokens=0),
    )
    result = await CoreAgent(
        config=cfg,
        llm_client=llm,
        history_store=store,
        tool_registry=registry,
        token_counter=SizeCounter(),
    ).run(REQUEST)
    assert result.error and result.error.code == "iteration_limit"
    assert len(llm.requests) == 2 and not tool.calls
    assert not store.histories[KEY][-1].tool_calls
    validate_history(store.histories[KEY])


@pytest.mark.asyncio
async def test_large_current_tool_result_is_not_compacted_or_reexecuted() -> None:
    calls = LLMResponse(
        Message(
            MessageRole.ASSISTANT,
            tool_calls=(ToolCall("once", "echo", json.dumps({"text": "x" * 4000})),),
        ),
        FinishReason.TOOL_CALLS,
    )
    tool = FakeTool()
    registry = ToolRegistry()
    registry.register(tool)
    store = FakeCompactingHistoryStore()
    llm = BudgetLLM([calls])
    cfg = AgentConfig(
        "test", allowed_tool_names=("echo",), context=ContextConfig(2000, 100, summary_tokens=100)
    )
    result = await CoreAgent(
        config=cfg,
        llm_client=llm,
        history_store=store,
        tool_registry=registry,
        token_counter=SizeCounter(),
    ).run(REQUEST)
    assert result.error and result.error.code == "protected_context_limit"
    assert len(llm.requests) == 1 and len(tool.calls) == 1
    assert store.histories[KEY][0].content == REQUEST.text
    validate_history(store.histories[KEY])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase", ["main_after_tool", "main_after_summary", "summary_after_summary"]
)
@pytest.mark.parametrize("failure", ["error", "timeout", "cancel", "unexpected"])
async def test_failed_llm_attempt_invalidates_aggregate_usage(phase: str, failure: str) -> None:
    from assistant.core import EventKind, JsonValue
    from assistant.core.state import RunState

    class CaptureAgent(CoreAgent):
        observed: RunState | None = None

        def _record(
            self, state: RunState, kind: EventKind, payload: dict[str, JsonValue] | None = None
        ) -> None:
            self.observed = state
            super()._record(state, kind, payload)

    class FailingLLM(BudgetLLM):
        second_started = asyncio.Event()

        async def complete_with_budget(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolDefinition],
            *,
            model: str,
            max_output_tokens: int,
        ) -> LLMResponse:
            if not self.requests:
                return await super().complete_with_budget(
                    messages, tools, model=model, max_output_tokens=max_output_tokens
                )
            self.second_started.set()
            if failure == "error":
                raise LLMError(OperationError("llm_unavailable", "Safe gateway error."))
            if failure == "unexpected":
                raise RuntimeError("Unexpected gateway failure")
            await asyncio.Event().wait()
            raise AssertionError("Unreachable")

    registry = ToolRegistry()
    registry.register(FakeTool())
    store = FakeCompactingHistoryStore()
    first = text("summary")
    budget = 3000 if phase == "main_after_summary" else 2000
    if phase == "main_after_tool":
        first = LLMResponse(
            Message(
                MessageRole.ASSISTANT, tool_calls=(ToolCall("first", "echo", '{"text":"ok"}'),)
            ),
            FinishReason.TOOL_CALLS,
            TokenUsage(10, 5, 15),
        )
        budget = 12000
    else:
        store.histories[KEY] = old_history()
    llm = FailingLLM([first])
    agent = CaptureAgent(
        config=AgentConfig(
            "test",
            allowed_tool_names=("echo",),
            llm_timeout_s=0.02 if failure == "timeout" else 1,
            context=ContextConfig(budget, 100, summary_tokens=100, safety_tokens=0),
        ),
        llm_client=llm,
        history_store=store,
        tool_registry=registry,
        token_counter=SizeCounter(),
    )
    if failure == "cancel":
        task = asyncio.create_task(agent.run(REQUEST))
        await asyncio.wait_for(llm.second_started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await agent.run(REQUEST)
        assert result.status == AgentStatus.FAILED
    assert len(llm.requests) == 1  # First reply has known usage; the second has no reply.
    assert llm.second_started.is_set()
    assert agent.observed is not None and agent.observed.usage is None


@pytest.mark.asyncio
async def test_successful_summary_and_main_usage_are_accumulated() -> None:
    from assistant.core.state import RunState

    class CaptureAgent(CoreAgent):
        usage: TokenUsage | None = None

        async def _save(self, state: RunState, timeout_s: float) -> None:
            self.usage = state.usage
            await super()._save(state, timeout_s)

    store = FakeCompactingHistoryStore()
    store.histories[KEY] = old_history()
    agent = CaptureAgent(
        config=AgentConfig(
            "test", context=ContextConfig(3000, 100, summary_tokens=100, safety_tokens=0)
        ),
        llm_client=BudgetLLM([text("compact"), text()]),
        history_store=store,
        token_counter=SizeCounter(),
    )
    result = await agent.run(REQUEST)
    assert result.status == AgentStatus.COMPLETED
    assert agent.usage == TokenUsage(20, 10, 30)
