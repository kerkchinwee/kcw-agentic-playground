from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .. import _tracing
from .types import ModelResponse, ToolCall, ToolSpec

_ROLE_TO_MESSAGE = {
    "user": HumanMessage,
    "assistant": AIMessage,
}


def _build_llm(
    *,
    model: str,
    max_tokens: int,
    tools: list[ToolSpec] | None,
    model_kwargs: dict[str, Any],
    base_url: str,
    api_key: str,
) -> Any:
    """Reaches any backend LangChain supports (Ollama, HuggingFace, Together, etc.)
    via its universal `init_chat_model`. `model` must use LangChain's
    "provider:model_name" syntax (e.g. "ollama:llama3.1"), and the matching
    integration package (e.g. langchain-ollama) must be installed.

    Only `model` and `max_tokens` are mandatory among the provider-agnostic
    settings - temperature, thinking/reasoning effort, top_p, etc. are
    optional and only sent if the caller actually provided them; unsupported
    ones surface as a normal error from the provider rather than being
    silently dropped.

    `base_url`/`api_key` are required, with no env var fallback: every caller,
    `Orchestrator`-driven or standalone `invoke`/`stream`, must say explicitly
    which account it's using.
    """
    kwargs: dict[str, Any] = {"max_tokens": max_tokens, "base_url": base_url, "api_key": api_key}
    kwargs.update({k: v for k, v in model_kwargs.items() if v is not None})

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
    max_tokens: int,
    tools: list[ToolSpec] | None,
    base_url: str,
    api_key: str,
    **model_kwargs: Any,
) -> ModelResponse:
    with _tracing.tracer.start_as_current_span("llm.invoke") as span:
        span.set_attribute("llm.model", model)
        span.set_attribute("llm.max_tokens", max_tokens)
        span.set_attribute("llm.system", system or "")
        span.set_attribute("llm.messages", json.dumps(messages))
        if model_kwargs:
            span.set_attribute("llm.model_kwargs", json.dumps(model_kwargs, default=str))
        if tools:
            span.set_attribute("llm.tool_names", [t.name for t in tools])

        llm = _build_llm(
            model=model,
            max_tokens=max_tokens,
            tools=tools,
            model_kwargs=model_kwargs,
            base_url=base_url,
            api_key=api_key,
        )
        lc_messages = _build_messages(messages, system)

        response = llm.invoke(lc_messages)

        tool_calls = [
            ToolCall(id=tc.get("id") or "", name=tc["name"], arguments=tc.get("args", {}))
            for tc in response.tool_calls
        ]

        usage = response.usage_metadata or {}

        result = ModelResponse(
            text=_extract_text(response.content),
            tool_calls=tool_calls,
            stop_reason=response.response_metadata.get("finish_reason", ""),
            usage={
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            },
            raw=response,
        )

        span.set_attribute("llm.response_text", result.text)
        span.set_attribute("llm.stop_reason", result.stop_reason)
        span.set_attribute("llm.usage.input_tokens", result.usage["input_tokens"])
        span.set_attribute("llm.usage.output_tokens", result.usage["output_tokens"])
        if tool_calls:
            span.set_attribute(
                "llm.response_tool_calls",
                json.dumps([{"name": tc.name, "arguments": tc.arguments} for tc in tool_calls], default=str),
            )
        return result


def stream(
    *,
    model: str,
    messages: list[dict[str, str]],
    system: str | None,
    max_tokens: int,
    tools: list[ToolSpec] | None,
    base_url: str,
    api_key: str,
    **model_kwargs: Any,
) -> Iterator[str]:
    """Yields text chunks as they arrive. Tool calls and usage are only
    available on the final aggregated message, so callers that need those
    should use `invoke()` instead.
    """
    with _tracing.tracer.start_as_current_span("llm.stream") as span:
        span.set_attribute("llm.model", model)
        span.set_attribute("llm.max_tokens", max_tokens)
        span.set_attribute("llm.system", system or "")
        span.set_attribute("llm.messages", json.dumps(messages))
        if model_kwargs:
            span.set_attribute("llm.model_kwargs", json.dumps(model_kwargs, default=str))

        llm = _build_llm(
            model=model,
            max_tokens=max_tokens,
            tools=tools,
            model_kwargs=model_kwargs,
            base_url=base_url,
            api_key=api_key,
        )
        lc_messages = _build_messages(messages, system)

        chunks: list[str] = []
        for chunk in llm.stream(lc_messages):
            text = _extract_text(chunk.content)
            if text:
                chunks.append(text)
                yield text

        span.set_attribute("llm.response_text", "".join(chunks))
