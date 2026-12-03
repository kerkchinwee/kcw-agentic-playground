from __future__ import annotations

import os

from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings

_DEFAULT_MODEL = "openai:text-embedding-3-small"


def build_embedder(*, genai_host: str, genai_key: str, model: str | None = None) -> Embeddings:
    """Builds an embedder tied to one agent's account - `genai_host`/`genai_key`
    are required with no env var fallback, so an embedder is never silently
    pointed at an account the caller didn't explicitly choose.
    """
    model = model or os.environ.get("KCW_AGENT_EMBEDDING_MODEL", _DEFAULT_MODEL)

    # Unlike the Anthropic SDK (used for chat), the OpenAI SDK's base_url must
    # already include the "/v1" path segment - it appends endpoint paths like
    # "/embeddings" directly onto base_url.
    base_url = f"{genai_host.rstrip('/')}/v1"
    return init_embeddings(model, base_url=base_url, api_key=genai_key)
