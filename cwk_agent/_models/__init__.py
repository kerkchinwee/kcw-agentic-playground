from __future__ import annotations

from collections.abc import Iterator

from . import langchain_provider
from .types import ModelResponse, ToolCall, ToolSpec


def invoke(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 1024,
    tools: list[ToolSpec] | None = None,
) -> ModelResponse:
    return langchain_provider.invoke(
        model=model,
        messages=messages,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
    )


def stream(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 1024,
    tools: list[ToolSpec] | None = None,
) -> Iterator[str]:
    return langchain_provider.stream(
        model=model,
        messages=messages,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
        tools=tools,
    )


__all__ = ["ModelResponse", "ToolCall", "ToolSpec", "invoke", "stream"]
