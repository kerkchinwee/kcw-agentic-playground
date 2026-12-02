from __future__ import annotations

from .. import _tracing
from .graph import compiled_graph
from .judge import JudgeResult
from .state import OrchestratorConfig, OrchestratorResponse


def run(*, query: str, config: OrchestratorConfig) -> OrchestratorResponse:
    """Runs one query through the control mechanism described in the README:
    cache lookup -> rewrite-and-validate or provider-down fallback on a hit,
    full reasoning + judge + retry-with-feedback on a miss or a stale hit.
    """
    with _tracing.tracer.start_as_current_span("orchestrator.run") as span:
        span.set_attribute("query", query)
        span.set_attribute("scope", config.scope)
        span.set_attribute("model", config.model)
        span.set_attribute("judge_model", config.judge_model)

        final_state = compiled_graph.invoke({"query": query, "config": config, "retries": 0})
        response = final_state["response"]

        span.set_attribute("response.source", response.source)
        span.set_attribute("response.tags", response.tags)
        return response


__all__ = ["run", "OrchestratorConfig", "OrchestratorResponse", "JudgeResult"]
