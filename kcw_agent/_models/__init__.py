from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from . import langchain_provider
from .types import ModelResponse, ToolCall, ToolSpec


def invoke(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None = None,
    max_tokens: int = 1024,
    tools: list[ToolSpec] | None = None,
    temperature: float | None = None,
    base_url: str,
    api_key: str,
    **model_kwargs: Any,
) -> ModelResponse:
    """`model`, `max_tokens`, `base_url`, and `api_key` are required.
    `temperature` is a common optional sampling param, named here for
    convenience; anything else provider-specific and optional (e.g.
    `thinking={"type": "adaptive"}`, `top_p`, ...) can be passed via
    `**model_kwargs` and is forwarded as-is - unset ones are simply never
    sent, no hardcoded allowlist to maintain.

    `base_url`/`api_key` say which account this call is made against - there
    is no env var fallback, so every call (whether made directly or via
    `Orchestrator`) must say explicitly which account it's using.
    """
    return langchain_provider.invoke(
        model=model,
        messages=messages,
        system=system,
        max_tokens=max_tokens,
        tools=tools,
        temperature=temperature,
        base_url=base_url,
        api_key=api_key,
        **model_kwargs,
    )


def stream(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None = None,
    max_tokens: int = 1024,
    tools: list[ToolSpec] | None = None,
    temperature: float | None = None,
    base_url: str,
    api_key: str,
    **model_kwargs: Any,
) -> Iterator[str]:
    return langchain_provider.stream(
        model=model,
        messages=messages,
        system=system,
        max_tokens=max_tokens,
        tools=tools,
        temperature=temperature,
        base_url=base_url,
        api_key=api_key,
        **model_kwargs,
    )


__all__ = ["ModelResponse", "ToolCall", "ToolSpec", "invoke", "stream"]
