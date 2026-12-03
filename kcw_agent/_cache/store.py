from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from typing import Any, Protocol

from ._similarity import get_cosine_similarity
from .types import CacheEntry, CacheHit, CacheKind


class CacheStore(Protocol):
    """Backend-agnostic boundary: text in, result out. Implementations own
    their own embedding step and similarity comparison.
    """

    def add(
        self,
        scope: str,
        kind: CacheKind,
        query: str,
        result: Any,
        *,
        ttl_seconds: float,
        metadata: dict[str, Any],
    ) -> None: ...

    def best_match(
        self, scope: str, kind: CacheKind, query: str, *, threshold: float
    ) -> CacheHit | None: ...

    def invalidate(self, entry_id: str) -> None: ...


class InMemoryStore(CacheStore):
    """Per-process cache with no persistence. Suited for short-lived state
    like the current conversation's context window - it dies with the
    process, which is fine since that's also the context's natural lifetime.
    """

    def __init__(self, embed: Callable[[str], list[float]]) -> None:
        self._entries: list[CacheEntry] = []
        self._embed = embed

    def add(
        self,
        scope: str,
        kind: CacheKind,
        query: str,
        result: Any,
        *,
        ttl_seconds: float,
        metadata: dict[str, Any],
    ) -> None:
        self._entries.append(
            CacheEntry(
                scope=scope,
                kind=kind,
                query=query,
                embedding=self._embed(query),
                result=result,
                created_at=time.time(),
                ttl_seconds=ttl_seconds,
                metadata=metadata,
            )
        )

    def best_match(
        self, scope: str, kind: CacheKind, query: str, *, threshold: float
    ) -> CacheHit | None:
        now = time.time()
        self._entries = [e for e in self._entries if not e.is_expired(now)]
        candidates = [e for e in self._entries if e.scope == scope and e.kind == kind]
        if not candidates:
            return None
        query_embedding = self._embed(query)
        best = max(candidates, key=lambda e: get_cosine_similarity(e.embedding, query_embedding))
        if get_cosine_similarity(best.embedding, query_embedding) < threshold:
            return None
        return CacheHit(entry_id=best.id, result=best.result)

    def invalidate(self, entry_id: str) -> None:
        self._entries = [e for e in self._entries if e.id != entry_id]


class SqliteStore:
    """Local file-backed cache that survives process restarts on the same
    host. Suited for conversation milestones and tool outputs - things worth
    keeping across turns/runs, but not shared across hosts/Lambda instances.
    """

    def __init__(self, path: str, embed: Callable[[str], list[float]]) -> None:
        self._path = path
        self._embed = embed
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    query TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    result TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    ttl_seconds REAL NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_scope_kind ON cache_entries(scope, kind)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def add(
        self,
        scope: str,
        kind: CacheKind,
        query: str,
        result: Any,
        *,
        ttl_seconds: float,
        metadata: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cache_entries
                    (id, scope, kind, query, embedding, result, created_at, ttl_seconds, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    scope,
                    kind.value,
                    query,
                    json.dumps(self._embed(query)),
                    json.dumps(result),
                    time.time(),
                    ttl_seconds,
                    json.dumps(metadata),
                ),
            )

    def best_match(
        self, scope: str, kind: CacheKind, query: str, *, threshold: float
    ) -> CacheHit | None:
        now = time.time()
        with self._connect() as conn:
            conn.execute("DELETE FROM cache_entries WHERE created_at + ttl_seconds < ?", (now,))
            rows = conn.execute(
                "SELECT id, embedding, result FROM cache_entries WHERE scope = ? AND kind = ?",
                (scope, kind.value),
            ).fetchall()

        if not rows:
            return None

        query_embedding = self._embed(query)
        best_id: str | None = None
        best_result: Any = None
        best_score = -1.0
        for entry_id, embedding_json, result_json in rows:
            score = get_cosine_similarity(json.loads(embedding_json), query_embedding)
            if score > best_score:
                best_score = score
                best_id = entry_id
                best_result = json.loads(result_json)

        if best_score < threshold:
            return None
        return CacheHit(entry_id=best_id, result=best_result)

    def invalidate(self, entry_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM cache_entries WHERE id = ?", (entry_id,))
