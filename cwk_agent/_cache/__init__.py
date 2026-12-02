from __future__ import annotations

import os

from .semantic_cache import SemanticCache
from .store import InMemoryStore, SqliteStore
from .types import CacheHit, CacheKind

_DB_PATH = os.environ.get("CWK_AGENT_CACHE_DB", "cwk_agent_cache.sqlite3")

# In-process, no persistence - for the current conversation's context window.
conversation_cache = SemanticCache(InMemoryStore(), default_ttl_seconds=1800)

# Local file - for conversation milestones and tool outputs (e.g. web search
# results) that are worth keeping across turns/runs on the same host.
persistent_cache = SemanticCache(SqliteStore(_DB_PATH), default_ttl_seconds=900)

__all__ = ["SemanticCache", "CacheKind", "CacheHit", "conversation_cache", "persistent_cache"]
