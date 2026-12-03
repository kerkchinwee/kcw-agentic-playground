from __future__ import annotations

from .. import _tracing
from .._cache import build_caches
from .graph import build_graph
from .judge import JudgeResult
from .state import OrchestratorConfig, OrchestratorResponse


class Orchestrator:
    """One compiled graph, owned by whoever constructs this.

    Construct one per agent and reuse it across calls to `run` - each
    `Orchestrator()` builds its own graph, cache pair, and embedder, so
    separate instances never share mutable state or credentials.

    `genai_host`/`genai_key`/`cache_db` are required with no env var
    fallback: the agent constructing this must be explicit about which
    account it's using and which file its persistent cache lives in,
    rather than silently picking up whatever happens to be in the
    environment. `agent_id` is tagged on every span this orchestrator
    emits, so traces stay attributable to a specific agent even though
    trace storage itself (`KCW_AGENT_TRACE_DB`) is shared across agents.
    `embedding_model` is optional and falls back to
    `KCW_AGENT_EMBEDDING_MODEL` when omitted.
    """

    def __init__(
        self,
        *,
        agent_id: str,
        genai_host: str,
        genai_key: str,
        cache_db: str,
        embedding_model: str | None = None,
    ) -> None:
        if not genai_host or not genai_key or not cache_db:
            raise ValueError("genai_host, genai_key, and cache_db are required - there is no env var fallback")

        self._agent_id = agent_id
        conversation_cache, persistent_cache = build_caches(
            genai_host=genai_host,
            genai_key=genai_key,
            cache_db=cache_db,
            embedding_model=embedding_model,
        )
        self._graph = build_graph(
            conversation_cache=conversation_cache,
            persistent_cache=persistent_cache,
            base_url=genai_host,
            api_key=genai_key,
        )

    def run(self, *, query: str, config: OrchestratorConfig) -> OrchestratorResponse:
        """Runs one query through the control mechanism described in the
        README: cache lookup -> rewrite-and-validate or provider-down
        fallback on a hit, full reasoning + judge + retry-with-feedback on a
        miss or a stale hit.
        """
        with _tracing.tracer.start_as_current_span("orchestrator.run") as span:
            span.set_attribute("agent_id", self._agent_id)
            span.set_attribute("query", query)
            span.set_attribute("scope", config.scope)
            span.set_attribute("model", config.model)
            span.set_attribute("judge_model", config.judge_model)

            final_state = self._graph.invoke({"query": query, "config": config, "retries": 0})
            response = final_state["response"]

            span.set_attribute("response.source", response.source)
            span.set_attribute("response.tags", response.tags)
            return response


__all__ = ["Orchestrator", "OrchestratorConfig", "OrchestratorResponse", "JudgeResult"]
