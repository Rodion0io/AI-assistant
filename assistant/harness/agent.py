"""Application assembly connecting CoreAgent to the LLM gateway and memory.

One call = one agent run. Per run the assembly:

1. recalls relevant long-term memories and adds them to the instructions as an
   explicitly untrusted data block;
2. registers the memory tools (owner = ``request.user_id``, never model arguments);
3. calls the model only through the gateway, with per-call JSON logs and token
   accounting (:class:`MeteredLLMClient`);
4. stores the dialogue through the given history store (short-term memory) with
   token-budgeted compaction when ``context`` is configured.
"""

from __future__ import annotations

from assistant.core import (
    AgentConfig,
    AgentRequest,
    AgentResult,
    AgentStatus,
    ContextConfig,
    HistoryStore,
)
from assistant.core.agent import CoreAgent
from assistant.core.tools import ToolRegistry

from .gateway import GatewayConfig, UsageLedger, create_metered_llm_client
from .memory import MEMORY_TOOL_NAMES, LongTermMemory, memory_tools
from .observability import TraceEventSink, mark_error, span

DEFAULT_INSTRUCTIONS = "Ты персональный ИИ-ассистент."

MEMORY_INSTRUCTIONS = (
    "У тебя есть долговременная память. Когда пользователь сообщает устойчивые сведения о "
    "себе (предпочтения, факты, планы), сохрани их через memory_save. Если ответ может "
    "зависеть от прошлых разговоров, используй memory_search или conversation_search. "
    "Если пользователь просит что-то забыть, используй memory_forget."
)


async def build_instructions(
    request: AgentRequest,
    base: str,
    long_term: LongTermMemory | None,
    *,
    recall_limit: int = 5,
) -> str:
    if long_term is None:
        return base
    parts = [base, MEMORY_INSTRUCTIONS]
    recall = await long_term.build_context(request.user_id, request.text, limit=recall_limit)
    if recall:
        parts.append(recall)
    return "\n\n".join(part for part in parts if part)


async def run_agent(
    request: AgentRequest,
    history_store: HistoryStore,
    *,
    gateway_config: GatewayConfig,
    instructions: str = DEFAULT_INSTRUCTIONS,
    long_term: LongTermMemory | None = None,
    context: ContextConfig | None = None,
    ledger: UsageLedger | None = None,
) -> AgentResult:
    """Run one Core agent request through the configured LiteLLM gateway."""

    registry = ToolRegistry()
    allowed: tuple[str, ...] = ()
    if long_term is not None:
        for tool in memory_tools(long_term):
            registry.register(tool)
        allowed = MEMORY_TOOL_NAMES

    labels = {"task_id": request.task_id}
    with span("agent.run", {**labels, "openinference.span.kind": "AGENT"}) as run_span:
        agent_config = AgentConfig(
            model=gateway_config.model,
            instructions=await build_instructions(request, instructions, long_term),
            llm_timeout_s=gateway_config.timeout_s,
            allowed_tool_names=allowed,
            context=context,
        )

        async with create_metered_llm_client(
            gateway_config, ledger=ledger, labels=labels
        ) as llm_client:
            agent = CoreAgent(
                config=agent_config,
                llm_client=llm_client,
                history_store=history_store,
                tool_registry=registry,
                event_sink=TraceEventSink(run_span),
            )
            result = await agent.run(request)
        run_span.set_attribute("agent.status", str(result.status))
        if result.status != AgentStatus.COMPLETED:
            mark_error(run_span, result.error.code if result.error else "agent_failed")
        return result
