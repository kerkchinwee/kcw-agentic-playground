from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .types import ModelResponse, ToolCall, ToolSpec

_ROLE_TO_MESSAGE = {
    "user": HumanMessage,
    "assistant": AIMessage,
}


def _build_llm(
    *,
    model: str,
    temperature: float | None,
    max_tokens: int,
    tools: list[ToolSpec] | None,
) -> Any:
    """Reaches any backend LangChain supports (Ollama, HuggingFace, Together, etc.)
    via its universal `init_chat_model`. `model` must use LangChain's
    "provider:model_name" syntax (e.g. "ollama:llama3.1"), and the matching
    integration package (e.g. langchain-ollama) must be installed.
    """
    kwargs: dict[str, Any] = {"max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature

    llm = init_chat_model(model, **kwargs)
    if tools:
        llm = llm.bind_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        )
    return llm


def _build_messages(messages: list[dict[str, str]], system: str | None) -> list[Any]:
    lc_messages: list[Any] = []
    if system is not None:
        lc_messages.append(SystemMessage(content=system))
    for m in messages:
        message_cls = _ROLE_TO_MESSAGE.get(m["role"])
        if message_cls is None:
            raise ValueError(f"Unsupported role: {m['role']!r}")
        lc_messages.append(message_cls(content=m["content"]))
    return lc_messages


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


def invoke(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None,
    temperature: float | None,
    max_tokens: int,
    tools: list[ToolSpec] | None,
) -> ModelResponse:
    llm = _build_llm(model=model, temperature=temperature, max_tokens=max_tokens, tools=tools)
    lc_messages = _build_messages(messages, system)

    response = llm.invoke(lc_messages)

    tool_calls = [
        ToolCall(id=tc.get("id") or "", name=tc["name"], arguments=tc.get("args", {}))
        for tc in response.tool_calls
    ]

    usage = response.usage_metadata or {}

    return ModelResponse(
        text=_extract_text(response.content),
        tool_calls=tool_calls,
        stop_reason=response.response_metadata.get("finish_reason", ""),
        usage={
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        },
        raw=response,
    )


def stream(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None,
    temperature: float | None,
    max_tokens: int,
    tools: list[ToolSpec] | None,
) -> Iterator[str]:
    """Yields text chunks as they arrive. Tool calls and usage are only
    available on the final aggregated message, so callers that need those
    should use `invoke()` instead.
    """
    llm = _build_llm(model=model, temperature=temperature, max_tokens=max_tokens, tools=tools)
    lc_messages = _build_messages(messages, system)

    for chunk in llm.stream(lc_messages):
        text = _extract_text(chunk.content)
        if text:
            yield text
