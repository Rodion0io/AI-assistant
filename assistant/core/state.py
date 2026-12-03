"""Private state owned by one invocation of CoreAgent.run."""

from dataclasses import dataclass, field

from .contracts import AgentEvent, AgentRequest, AgentResult, Message, TokenUsage


@dataclass(slots=True)
class RunState:
    request: AgentRequest
    deadline: float
    history: tuple[Message, ...] = ()
    messages: list[Message] = field(default_factory=list)
    iterations: int = 0
    usage: TokenUsage | None = None
    result: AgentResult | None = None
    commit_messages: tuple[Message, ...] | None = None
    commit_result: AgentResult | None = None
    committed: bool = False
    events: list[AgentEvent] = field(default_factory=list)
