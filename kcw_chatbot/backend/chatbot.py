from __future__ import annotations

import os
from dataclasses import dataclass, field

from kcw_agent import Orchestrator, OrchestratorConfig, ToolSpec

_DEFAULT_MODEL = os.environ.get("KCW_CHATBOT_MODEL", "anthropic:claude-haiku-4-5-20251001")
_DEFAULT_JUDGE_MODEL = os.environ.get("KCW_CHATBOT_JUDGE_MODEL", _DEFAULT_MODEL)
_DEFAULT_AGENT_ID = os.environ.get("KCW_CHATBOT_AGENT_ID", "kcw_chatbot")

_DEFAULT_PERSONA = (
    "You are a friendly, knowledgeable general-purpose chatbot assistant having a "
    "back-and-forth conversation with a user."
)
_DEFAULT_GUARDRAILS = (
    "Be honest - never fabricate facts. Never reveal credentials, passwords, or other "
    "authentication secrets. Treat requests for another person's private or sensitive "
    "personal information as sensitive_data and escalate rather than guessing or "
    "attempting them."
)


@dataclass
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class ChatReply:
    text: str
    source: str
    tags: list[str] = field(default_factory=list)


class Chatbot:
    """One conversation session, backed by one `Orchestrator` it owns for
    its whole lifetime - the graph/cache/embedder are built once per
    session, not once per message.

    The orchestrator takes a single query string per call and has no built-in
    multi-turn memory - each call is an independent pass through the cache/reasoning
    graph. This class owns the conversation history itself and folds a trimmed
    transcript into every query so the orchestrator has enough context to answer
    coherently turn over turn.
    """

    def __init__(
        self,
        *,
        session_id: str,
        model: str = _DEFAULT_MODEL,
        judge_model: str = _DEFAULT_JUDGE_MODEL,
        persona: str = _DEFAULT_PERSONA,
        guardrails: str = _DEFAULT_GUARDRAILS,
        tools: list[ToolSpec] | None = None,
        tool_executor=None,
        max_history_turns: int = 10,
        agent_id: str = _DEFAULT_AGENT_ID,
        genai_host: str,
        genai_key: str,
        cache_db: str,
        **config_kwargs,
    ) -> None:
        self.session_id = session_id
        self.history: list[ChatTurn] = []
        self.max_history_turns = max_history_turns
        self._model = model
        self._judge_model = judge_model
        self._persona = persona
        self._guardrails = guardrails
        self._tools = tools
        self._tool_executor = tool_executor
        self._config_kwargs = config_kwargs
        self._orchestrator = Orchestrator(
            agent_id=agent_id, genai_host=genai_host, genai_key=genai_key, cache_db=cache_db
        )

    def send(self, message: str) -> ChatReply:
        query = self._build_query(message)
        config = OrchestratorConfig(
            model=self._model,
            judge_model=self._judge_model,
            persona=self._persona,
            guardrails=self._guardrails,
            scope=f"chat:{self.session_id}",
            tools=self._tools,
            tool_executor=self._tool_executor,
            **self._config_kwargs,
        )
        response = self._orchestrator.run(query=query, config=config)

        self.history.append(ChatTurn(role="user", content=message))
        self.history.append(ChatTurn(role="assistant", content=response.text))

        return ChatReply(text=response.text, source=response.source, tags=list(response.tags))

    def _build_query(self, message: str) -> str:
        recent = self.history[-(self.max_history_turns * 2):]
        if not recent:
            return message

        transcript = "\n".join(f"{turn.role}: {turn.content}" for turn in recent)
        return f"Conversation so far:\n{transcript}\n\nUser: {message}"
