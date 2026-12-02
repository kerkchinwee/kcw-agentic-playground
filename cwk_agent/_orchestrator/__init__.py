from __future__ import annotations

from .graph import compiled_graph
from .judge import JudgeResult
from .state import OrchestratorConfig, OrchestratorResponse


def run(*, query: str, config: OrchestratorConfig) -> OrchestratorResponse:
    """Runs one query through the control mechanism described in the README:
    cache lookup -> rewrite-and-validate or provider-down fallback on a hit,
    full reasoning + judge + retry-with-feedback on a miss or a stale hit.
    """
    final_state = compiled_graph.invoke({"query": query, "config": config, "retries": 0})
    return final_state["response"]


__all__ = ["run", "OrchestratorConfig", "OrchestratorResponse", "JudgeResult"]
