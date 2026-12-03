from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

from .._cache.types import CacheHit, CacheKind
from .._models.types import ToolSpec
from .judge import JudgeResult


@dataclass
class OrchestratorConfig:
    """Everything the orchestrator needs that the caller supplies - mirrors
    `invoke(tools=...)`'s existing pattern of keeping models/tools caller-owned
    rather than hardcoded here.
    """

    model: str
    judge_model: str
    persona: str
    guardrails: str
    scope: str
    kind: CacheKind = CacheKind.REASONING
    tools: list[ToolSpec] | None = None
    tool_executor: Any = None  # Callable[[str, dict[str, Any]], str] | None
    max_tokens: int = 1024
    temperature: float | None = None
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    match_threshold: float = 0.8
    max_retries: int = 2
    max_tool_iterations: int = 6


@dataclass
class OrchestratorResponse:
    text: str
    source: str  # "cache_rewrite" | "cache_fallback" | "full_reasoning" | "needs_human_feedback" | "needs_clarification"
    tags: list[str] = field(default_factory=list)
    judge_result: JudgeResult | None = None


class GraphState(TypedDict, total=False):
    query: str
    config: OrchestratorConfig

    cache_hit: CacheHit | None
    cache_tier: Any  # the SemanticCache tier `cache_hit` came from, for invalidation
    provider_reachable: bool

    reasoning_text: str
    tool_transcript: str | None  # tool_name(args) -> result, one per call made during full_reasoning
    is_stale: bool
    escalation: str | None  # "tool_unavailable" | "sensitive_data" | "policy" | "other" | "needs_clarification"

    judge_result: JudgeResult | None
    retries: int
    feedback: str | None

    response: OrchestratorResponse
