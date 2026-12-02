from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CacheKind(str, Enum):
    TOOL_OUTPUT = "tool_output"
    REASONING = "reasoning"
    MILESTONE = "milestone"
    CONTEXT = "context"


@dataclass
class CacheEntry:
    scope: str
    kind: CacheKind
    query: str
    embedding: list[float]
    result: Any
    created_at: float
    ttl_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def is_expired(self, now: float) -> bool:
        return now - self.created_at > self.ttl_seconds


@dataclass
class CacheHit:
    """What a successful `best_match` returns: the cached result plus enough
    to act on the entry later (e.g. `SemanticCache.invalidate`) without
    re-running the similarity search.
    """

    entry_id: str
    result: Any
