"""Private state owned by one invocation of CoreAgent.run."""

from dataclasses import dataclass, field

from .contracts import (
    AgentEvent,
    AgentRequest,
    AgentResult,
    ContextSummary,
    Message,
    TokenUsage,
    ToolCall,
)
from .instructions.agents import AgentsSession, WorkspaceInstruction


@dataclass(slots=True)
class RunState:
    request: AgentRequest
    deadline: float
    instruction_session: AgentsSession | None = None
    workspace_instructions: tuple[WorkspaceInstruction, ...] = ()
    target_directory: str = "."
    instructions_changed: bool = False
    instruction_mutation_path: str | None = None
    skill_mutation_path: str | None = None
    shell_attempted: bool = False
    history: tuple[Message, ...] = ()
    history_revision: str | None = None
    summary: ContextSummary | None = None
    summary_update: ContextSummary | None = None
    compaction_attempts: int = 0
    forced_compaction: bool = False
    commit_summary: ContextSummary | None = None
    messages: list[Message] = field(default_factory=list)
    pending_calls: list[ToolCall] = field(default_factory=list)
    active_tool_call_id: str | None = None
    seen_tool_call_ids: set[str] = field(default_factory=set)
    iterations: int = 0
    usage: TokenUsage | None = None
    result: AgentResult | None = None
    commit_messages: tuple[Message, ...] | None = None
    commit_result: AgentResult | None = None
    committed: bool = False
    events: list[AgentEvent] = field(default_factory=list)
