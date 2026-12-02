from __future__ import annotations

import os

from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings

_DEFAULT_MODEL = "openai:text-embedding-3-small"

_embedder: Embeddings | None = None


def get_embedder() -> Embeddings:
    global _embedder
    if _embedder is None:
        model = os.environ.get("CWK_AGENT_EMBEDDING_MODEL", _DEFAULT_MODEL)
        _embedder = init_embeddings(model)
    return _embedder


def embed(text: str) -> list[float]:
    return get_embedder().embed_query(text)
