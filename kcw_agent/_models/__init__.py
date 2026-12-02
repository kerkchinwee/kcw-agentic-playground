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
    **model_kwargs: Any,
) -> ModelResponse:
    """Only `model` and `max_tokens` are required. `temperature` is a common
    optional sampling param, named here for convenience; anything else
    provider-specific and optional (e.g. `thinking={"type": "adaptive"}`,
    `top_p`, ...) can be passed via `**model_kwargs` and is forwarded as-is -
    unset ones are simply never sent, no hardcoded allowlist to maintain.
    """
    return langchain_provider.invoke(
        model=model,
        messages=messages,
        system=system,
        max_tokens=max_tokens,
        tools=tools,
        temperature=temperature,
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
    **model_kwargs: Any,
) -> Iterator[str]:
    return langchain_provider.stream(
        model=model,
        messages=messages,
        system=system,
        max_tokens=max_tokens,
        tools=tools,
        temperature=temperature,
        **model_kwargs,
    )


__all__ = ["ModelResponse", "ToolCall", "ToolSpec", "invoke", "stream"]
