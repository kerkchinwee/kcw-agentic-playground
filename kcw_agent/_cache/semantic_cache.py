from __future__ import annotations

from typing import Any

from .store import CacheStore
from .types import CacheHit, CacheKind

DEFAULT_THRESHOLD = 0.85


class SemanticCache:
    """Caches results by meaning rather than exact text, so paraphrased
    requests ("recipe of a Cheese Cake" vs "how to bake a cheese cake") hit
    the same entry instead of repeating reasoning or tool calls.

    `scope` isolates cache entries per user/purpose (e.g. "{user_id}:{purpose}")
    so one user's agent run never sees another's cached results. `kind`
    additionally isolates tool outputs, reasoning results, and conversation
    milestones from each other. TTLs default short, since cached facts and
    reasoning go stale and must stay grounded to what was actually true when
    computed.

    Backed by a `CacheStore` - swap it to change where/how entries are
    embedded and matched (in-process or local file).
    """

    def __init__(self, store: CacheStore, *, default_ttl_seconds: float = 900) -> None:
        self._store = store
        self._default_ttl_seconds = default_ttl_seconds

    def get(
        self,
        scope: str,
        kind: CacheKind,
        query: str,
        *,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> CacheHit | None:
        return self._store.best_match(scope, kind, query, threshold=threshold)

    def put(
        self,
        scope: str,
        kind: CacheKind,
        query: str,
        result: Any,
        *,
        ttl_seconds: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._store.add(
            scope,
            kind,
            query,
            result,
            ttl_seconds=ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds,
            metadata=metadata or {},
        )

    def invalidate(self, entry_id: str) -> None:
        self._store.invalidate(entry_id)
