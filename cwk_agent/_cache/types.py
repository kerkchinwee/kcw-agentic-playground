from __future__ import annotations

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

    def is_expired(self, now: float) -> bool:
        return now - self.created_at > self.ttl_seconds
