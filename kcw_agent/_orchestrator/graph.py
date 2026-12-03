from __future__ import annotations

import json

from langgraph.graph import END, START, StateGraph

from .. import _models, _tracing
from .._cache import SemanticCache
from . import judge as judge_mod
from .prompts import build_rewrite_prompt, build_system_prompt
from .state import GraphState, OrchestratorResponse

_STALE_MARKER = "STALE"
_NEEDS_HUMAN_PREFIX = "NEEDS_HUMAN:"
_NEEDS_CLARIFICATION_PREFIX = "NEEDS_CLARIFICATION:"
_NEEDS_HUMAN_CATEGORIES = {"tool_unavailable", "sensitive_data", "policy"}


def _cache_lookup_router(state: GraphState) -> str:
    return "hit" if state.get("cache_hit") is not None else "miss"


def _rewrite_router(state: GraphState) -> str:
    if not state.get("provider_reachable", False):
        return "fallback"
    if state.get("is_stale"):
        return "stale"
    return "fresh"


def _invalidate(state: GraphState) -> dict:
    hit = state["cache_hit"]
    tier = state["cache_tier"]
    with _tracing.tracer.start_as_current_span("orchestrator.invalidate") as span:
        span.set_attribute("entry_id", hit.entry_id)
        tier.invalidate(hit.entry_id)
    return {}


def _full_reasoning_router(state: GraphState) -> str:
    escalation = state.get("escalation")
    if escalation == "needs_clarification":
        return "clarify"
    if escalation in _NEEDS_HUMAN_CATEGORIES or escalation == "other":
        return "escalate_immediate"
    return "judge"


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
    retries = state.get("retries", 0) + 1
    with _tracing.tracer.start_as_current_span("orchestrator.prepare_retry") as span:
        span.set_attribute("retries", retries)
        span.set_attribute("failed_criteria", result.failed_criteria)
    return {"retries": retries, "feedback": feedback}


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


def _escalate_immediate_response(state: GraphState) -> dict:
    category = state.get("escalation", "other")
    return {
        "response": OrchestratorResponse(
            text=state["reasoning_text"],
            source="needs_human_feedback",
            tags=["needs_human_feedback", category],
        )
    }


def _clarification_response(state: GraphState) -> dict:
    return {
        "response": OrchestratorResponse(
            text=state["reasoning_text"],
            source="needs_clarification",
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


def build_graph(
    *,
    conversation_cache: SemanticCache,
    persistent_cache: SemanticCache,
    base_url: str,
    api_key: str,
):
    """Builds a fresh compiled graph bound to one agent's cache pair and
    account. Call this once per `Orchestrator` - the graph is cheap,
    I/O-free wiring to build, so there's no need to share one instance (or
    its underlying caches/account) across orchestrators.
    """

    def _cache_lookup(state: GraphState) -> dict:
        cfg = state["config"]
        query = state["query"]

        with _tracing.tracer.start_as_current_span("orchestrator.cache_lookup") as span:
            span.set_attribute("query", query)
            span.set_attribute("scope", cfg.scope)
            span.set_attribute("kind", cfg.kind.value)

            hit = conversation_cache.get(cfg.scope, cfg.kind, query, threshold=cfg.match_threshold)
            tier = conversation_cache
            if hit is None:
                hit = persistent_cache.get(cfg.scope, cfg.kind, query, threshold=cfg.match_threshold)
                tier = persistent_cache

            span.set_attribute("cache_hit", hit is not None)
            if hit is not None:
                span.set_attribute(
                    "cache_tier", "conversation" if tier is conversation_cache else "persistent"
                )

        return {"cache_hit": hit, "cache_tier": tier if hit is not None else None}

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

        with _tracing.tracer.start_as_current_span("orchestrator.rewrite_or_fallback") as span:
            try:
                response = _models.invoke(
                    model=cfg.model,
                    messages=[{"role": "user", "content": prompt}],
                    system=system,
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    tools=None,
                    base_url=base_url,
                    api_key=api_key,
                    **cfg.model_kwargs,
                )
            except Exception as exc:
                span.set_attribute("provider_reachable", False)
                span.record_exception(exc)
                return {"provider_reachable": False}

            text = response.text.strip()
            is_stale = text == _STALE_MARKER
            span.set_attribute("provider_reachable", True)
            span.set_attribute("is_stale", is_stale)
            if is_stale:
                return {"provider_reachable": True, "is_stale": True}
            return {"provider_reachable": True, "is_stale": False, "reasoning_text": text}

    def _full_reasoning(state: GraphState) -> dict:
        cfg = state["config"]
        system = build_system_prompt(persona=cfg.persona, guardrails=cfg.guardrails, tools=cfg.tools)

        user_content = state["query"]
        feedback = state.get("feedback")
        if feedback:
            user_content += f"\n\n(Your previous attempt failed review: {feedback}. Address this.)"

        messages: list[dict[str, str]] = [{"role": "user", "content": user_content}]
        response = None
        transcript_entries: list[str] = []

        with _tracing.tracer.start_as_current_span("orchestrator.full_reasoning") as span:
            span.set_attribute("retries", state.get("retries", 0))
            iterations = 0
            for _ in range(cfg.max_tool_iterations):
                iterations += 1
                response = _models.invoke(
                    model=cfg.model,
                    messages=messages,
                    system=system,
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    tools=cfg.tools,
                    base_url=base_url,
                    api_key=api_key,
                    **cfg.model_kwargs,
                )
                if not response.tool_calls or cfg.tool_executor is None:
                    break

                tool_results = []
                for tc in response.tool_calls:
                    with _tracing.tracer.start_as_current_span("orchestrator.tool_call") as tool_span:
                        tool_span.set_attribute("tool.name", tc.name)
                        tool_span.set_attribute("tool.arguments", json.dumps(tc.arguments, default=str))
                        result = cfg.tool_executor(tc.name, tc.arguments)
                        tool_span.set_attribute("tool.result", str(result))
                    tool_results.append(f"{tc.name} -> {result}")
                    transcript_entries.append(
                        f"{tc.name}({json.dumps(tc.arguments, default=str)}) -> {result}"
                    )

                messages.append({"role": "assistant", "content": response.text or "(calling tools)"})
                messages.append({"role": "user", "content": "Tool results:\n" + "\n".join(tool_results)})

            span.set_attribute("tool_iterations", iterations)
            text = response.text.strip()
            span.set_attribute("reasoning_text", text)
            tool_transcript = "\n".join(transcript_entries) if transcript_entries else None
            if tool_transcript:
                span.set_attribute("tool_transcript", tool_transcript)

            marker_text = text
            if len(marker_text) >= 2 and marker_text[0] == marker_text[-1] and marker_text[0] in "`\"'":
                marker_text = marker_text[1:-1].strip()

            if marker_text.startswith(_NEEDS_HUMAN_PREFIX):
                remainder = marker_text[len(_NEEDS_HUMAN_PREFIX):].strip()
                category, _, reason = remainder.partition(":")
                category = category.strip()
                if category not in _NEEDS_HUMAN_CATEGORIES:
                    category, reason = "other", remainder
                span.set_attribute("escalation", category)
                return {"reasoning_text": reason.strip(), "escalation": category, "tool_transcript": tool_transcript}
            if marker_text.startswith(_NEEDS_CLARIFICATION_PREFIX):
                span.set_attribute("escalation", "needs_clarification")
                return {
                    "reasoning_text": marker_text[len(_NEEDS_CLARIFICATION_PREFIX):].strip(),
                    "escalation": "needs_clarification",
                    "tool_transcript": tool_transcript,
                }

        return {"reasoning_text": response.text, "tool_transcript": tool_transcript}

    def _judge(state: GraphState) -> dict:
        cfg = state["config"]
        with _tracing.tracer.start_as_current_span("orchestrator.judge") as span:
            result = judge_mod.validate(
                query=state["query"],
                reasoning_text=state["reasoning_text"],
                tool_transcript=state.get("tool_transcript"),
                persona=cfg.persona,
                guardrails=cfg.guardrails,
                judge_model=cfg.judge_model,
                base_url=base_url,
                api_key=api_key,
            )
            span.set_attribute("judge.fulfillment", result.fulfillment)
            span.set_attribute("judge.groundedness", result.groundedness)
            span.set_attribute("judge.guardrail_compliance", result.guardrail_compliance)
            span.set_attribute("judge.passed", result.passed)
            span.set_attribute("judge.feedback", result.feedback)
        return {"judge_result": result}

    def _cache_write(state: GraphState) -> dict:
        cfg = state["config"]
        with _tracing.tracer.start_as_current_span("orchestrator.cache_write"):
            conversation_cache.put(cfg.scope, cfg.kind, state["query"], state["reasoning_text"])
            persistent_cache.put(cfg.scope, cfg.kind, state["query"], state["reasoning_text"])
        return {}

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
    graph.add_node("escalate_immediate_response", _escalate_immediate_response)
    graph.add_node("clarification_response", _clarification_response)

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
    graph.add_conditional_edges(
        "full_reasoning",
        _full_reasoning_router,
        {
            "judge": "judge",
            "escalate_immediate": "escalate_immediate_response",
            "clarify": "clarification_response",
        },
    )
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
    graph.add_edge("escalate_immediate_response", END)
    graph.add_edge("clarification_response", END)

    return graph.compile()
