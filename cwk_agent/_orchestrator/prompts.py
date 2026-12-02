from __future__ import annotations

from .._models.types import ToolSpec

_COT_INSTRUCTIONS = (
    "Think step by step before answering. Work through the reasoning needed to "
    "address the query fully and accurately, then give a direct final answer."
)


def build_system_prompt(
    *,
    persona: str,
    guardrails: str,
    tools: list[ToolSpec] | None = None,
) -> str:
    """Composes the system prompt for either branch in the orchestrator's flow.

    `tools` is only passed (and only renders tool metadata) on the
    `full_reasoning` path - the `rewrite_from_cache` path never calls tools, so
    it doesn't need to know they exist.
    """
    sections = [persona.strip(), f"Guardrails:\n{guardrails.strip()}"]

    if tools:
        tool_lines = "\n".join(f"- {t.name}: {t.description}" for t in tools)
        sections.append(f"Available tools:\n{tool_lines}")

    sections.append(_COT_INSTRUCTIONS)
    return "\n\n".join(sections)


def build_rewrite_prompt(*, query: str, cached_result: str) -> str:
    return (
        "A semantically similar question was answered previously. Reuse that "
        "answer only if it is still accurate for the new question; tailor its "
        "wording to the new question's exact phrasing.\n\n"
        f"Previous answer: {cached_result}\n\n"
        f"New question: {query}\n\n"
        "First decide: is the previous answer still factually accurate and "
        "relevant for the new question? If yes, respond with the tailored "
        "answer directly. If no - facts may have changed, or the match is not "
        "actually a good substantive fit - respond with exactly the single "
        "token STALE and nothing else."
    )
