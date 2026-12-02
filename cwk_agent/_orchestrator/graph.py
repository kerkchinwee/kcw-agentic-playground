from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .. import _models
from .._cache import conversation_cache, persistent_cache
from . import judge as judge_mod
from .prompts import build_rewrite_prompt, build_system_prompt
from .state import GraphState, OrchestratorResponse

_STALE_MARKER = "STALE"


def _cache_lookup(state: GraphState) -> dict:
    cfg = state["config"]
    query = state["query"]

    hit = conversation_cache.get(cfg.scope, cfg.kind, query, threshold=cfg.match_threshold)
    tier = conversation_cache
    if hit is None:
        hit = persistent_cache.get(cfg.scope, cfg.kind, query, threshold=cfg.match_threshold)
        tier = persistent_cache

    return {"cache_hit": hit, "cache_tier": tier if hit is not None else None}


def _cache_lookup_router(state: GraphState) -> str:
    return "hit" if state.get("cache_hit") is not None else "miss"


def _rewrite_or_fallback(state: GraphState) -> dict:
    """Tries to rewrite the cached answer for the new query. A provider-level
    failure here (connection error, auth failure, etc.) is exactly "provider
    not reachable" - there's no separate heartbeat call, we just attempt the
    real work and treat failure as the fallback signal.
    """
    cfg = state["config"]
    hit = state["cache_hit"]
    system = build_system_prompt(persona=cfg.persona, guardrails=cfg.guardrails)
    prompt = build_rewrite_prompt(query=state["query"], cached_result=hit.result)

    try:
        response = _models.invoke(
            model=cfg.model,
            messages=[{"role": "user", "content": prompt}],
            system=system,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            tools=None,
            **cfg.model_kwargs,
        )
    except Exception:
        return {"provider_reachable": False}

    text = response.text.strip()
    if text == _STALE_MARKER:
        return {"provider_reachable": True, "is_stale": True}
    return {"provider_reachable": True, "is_stale": False, "reasoning_text": text}


def _rewrite_router(state: GraphState) -> str:
    if not state.get("provider_reachable", False):
        return "fallback"
    if state.get("is_stale"):
        return "stale"
    return "fresh"


def _invalidate(state: GraphState) -> dict:
    hit = state["cache_hit"]
    tier = state["cache_tier"]
    tier.invalidate(hit.entry_id)
    return {}


def _full_reasoning(state: GraphState) -> dict:
    cfg = state["config"]
    system = build_system_prompt(persona=cfg.persona, guardrails=cfg.guardrails, tools=cfg.tools)

    user_content = state["query"]
    feedback = state.get("feedback")
    if feedback:
        user_content += f"\n\n(Your previous attempt failed review: {feedback}. Address this.)"

    messages: list[dict[str, str]] = [{"role": "user", "content": user_content}]
    response = None

    for _ in range(cfg.max_tool_iterations):
        response = _models.invoke(
            model=cfg.model,
            messages=messages,
            system=system,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            tools=cfg.tools,
            **cfg.model_kwargs,
        )
        if not response.tool_calls or cfg.tool_executor is None:
            break

        tool_results = [
            f"{tc.name} -> {cfg.tool_executor(tc.name, tc.arguments)}" for tc in response.tool_calls
        ]
        messages.append({"role": "assistant", "content": response.text or "(calling tools)"})
        messages.append({"role": "user", "content": "Tool results:\n" + "\n".join(tool_results)})

    return {"reasoning_text": response.text}


def _judge(state: GraphState) -> dict:
    cfg = state["config"]
    result = judge_mod.validate(
        query=state["query"],
        reasoning_text=state["reasoning_text"],
        persona=cfg.persona,
        guardrails=cfg.guardrails,
        judge_model=cfg.judge_model,
    )
    return {"judge_result": result}


def _judge_router(state: GraphState) -> str:
    cfg = state["config"]
    result = state["judge_result"]
    if result.passed:
        return "pass"
    if state.get("retries", 0) < cfg.max_retries:
        return "retry"
    return "escalate"


def _prepare_retry(state: GraphState) -> dict:
    result = state["judge_result"]
    feedback = f"Failed: {', '.join(result.failed_criteria)}. {result.feedback}"
    return {"retries": state.get("retries", 0) + 1, "feedback": feedback}


def _cache_write(state: GraphState) -> dict:
    cfg = state["config"]
    conversation_cache.put(cfg.scope, cfg.kind, state["query"], state["reasoning_text"])
    persistent_cache.put(cfg.scope, cfg.kind, state["query"], state["reasoning_text"])
    return {}


def _cache_rewrite_response(state: GraphState) -> dict:
    return {"response": OrchestratorResponse(text=state["reasoning_text"], source="cache_rewrite")}


def _cache_fallback_response(state: GraphState) -> dict:
    hit = state["cache_hit"]
    return {
        "response": OrchestratorResponse(
            text=str(hit.result), source="cache_fallback", tags=["degraded"]
        )
    }


def _full_reasoning_response(state: GraphState) -> dict:
    return {
        "response": OrchestratorResponse(
            text=state["reasoning_text"], source="full_reasoning", judge_result=state["judge_result"]
        )
    }


def _escalate_response(state: GraphState) -> dict:
    result = state["judge_result"]
    tags = ["needs_human_feedback", *result.failed_criteria, f"retries={state.get('retries', 0)}"]
    return {
        "response": OrchestratorResponse(
            text=state["reasoning_text"],
            source="needs_human_feedback",
            tags=tags,
            judge_result=result,
        )
    }


def _build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("cache_lookup", _cache_lookup)
    graph.add_node("rewrite_or_fallback", _rewrite_or_fallback)
    graph.add_node("invalidate", _invalidate)
    graph.add_node("full_reasoning", _full_reasoning)
    graph.add_node("judge", _judge)
    graph.add_node("prepare_retry", _prepare_retry)
    graph.add_node("cache_write", _cache_write)
    graph.add_node("cache_rewrite_response", _cache_rewrite_response)
    graph.add_node("cache_fallback_response", _cache_fallback_response)
    graph.add_node("full_reasoning_response", _full_reasoning_response)
    graph.add_node("escalate_response", _escalate_response)

    graph.add_edge(START, "cache_lookup")
    graph.add_conditional_edges(
        "cache_lookup", _cache_lookup_router, {"hit": "rewrite_or_fallback", "miss": "full_reasoning"}
    )
    graph.add_conditional_edges(
        "rewrite_or_fallback",
        _rewrite_router,
        {
            "fallback": "cache_fallback_response",
            "stale": "invalidate",
            "fresh": "cache_rewrite_response",
        },
    )
    graph.add_edge("invalidate", "full_reasoning")
    graph.add_edge("full_reasoning", "judge")
    graph.add_conditional_edges(
        "judge",
        _judge_router,
        {"pass": "cache_write", "retry": "prepare_retry", "escalate": "escalate_response"},
    )
    graph.add_edge("prepare_retry", "full_reasoning")
    graph.add_edge("cache_write", "full_reasoning_response")

    graph.add_edge("cache_rewrite_response", END)
    graph.add_edge("cache_fallback_response", END)
    graph.add_edge("full_reasoning_response", END)
    graph.add_edge("escalate_response", END)

    return graph.compile()


compiled_graph = _build_graph()
