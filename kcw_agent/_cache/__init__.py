from __future__ import annotations

from ._embeddings import build_embedder
from .semantic_cache import SemanticCache
from .store import InMemoryStore, SqliteStore
from .types import CacheHit, CacheKind


def build_caches(
    *,
    genai_host: str,
    genai_key: str,
    cache_db: str,
    embedding_model: str | None = None,
) -> tuple[SemanticCache, SemanticCache]:
    """Builds one agent's conversation/persistent cache pair, each backed by
    an embedder scoped to that agent's own account - call this once per
    `Orchestrator` so separate agents never share cache storage or embedder
    credentials.

    `cache_db`, like `genai_host`/`genai_key`, is required with no env var
    fallback: which file an agent's persistent cache lives in is an explicit
    per-agent choice, not something to pick up silently from the environment.
    """
    embed = build_embedder(genai_host=genai_host, genai_key=genai_key, model=embedding_model).embed_query

    # In-process, no persistence - for the current conversation's context window.
    conversation_cache = SemanticCache(InMemoryStore(embed), default_ttl_seconds=1800)

    # Local file - for conversation milestones and tool outputs (e.g. web search
    # results) that are worth keeping across turns/runs on the same host.
    persistent_cache = SemanticCache(SqliteStore(cache_db, embed), default_ttl_seconds=900)

    return conversation_cache, persistent_cache


__all__ = ["SemanticCache", "CacheKind", "CacheHit", "build_caches"]
