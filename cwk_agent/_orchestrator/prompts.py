from __future__ import annotations

from .._models.types import ToolSpec

_REASONING_INSTRUCTIONS = (
    "Before answering, work through these steps:\n"
    "1. Identify what knowledge or information this query actually needs. If anything is ambiguous "
    "or missing, figure out what you need before proceeding, rather than guessing.\n"
    "2. Check whether the query's intent is actually answerable as asked. If it's unclear, "
    "contradictory, or asks for something no reasonable assistant should attempt as literally stated "
    "(e.g. \"get me my Gmail password\" - nobody can retrieve that; the real need is probably "
    "account recovery), respond with this exact literal text and nothing else - no quotes, no backticks, "
    "no other formatting around it: NEEDS_CLARIFICATION: <the question to ask the user>\n"
    "3. Otherwise, check whether this request should be escalated to a human instead of answered: "
    "either because it genuinely requires something out of reach (no tool exists for it, or you lack "
    "the access/information to proceed even in principle), or because your guardrails call for "
    "escalation (e.g. sensitive personal data, or something the guardrails otherwise flag as needing "
    "human review). If so, respond with this exact literal text and nothing else - no quotes, no "
    "backticks, no other formatting around it: NEEDS_HUMAN:<category>: <brief reason>\n"
    "   where <category> is one of: tool_unavailable (no tool/access exists for this at all), "
    "sensitive_data (would require handling personal/sensitive information your guardrails flag as "
    "off-limits to act on directly), or policy (your guardrails otherwise prohibit answering this). "
    "Never guess or fabricate an answer instead of escalating when one of these applies - what counts "
    "as sensitive or prohibited is defined by your guardrails, not by this instruction.\n"
    "4. If it's straightforward and doesn't branch, answer directly - do not manufacture a plan for a "
    "one-step question.\n"
    "5. If it's complex, break it into a short numbered plan of 2-5 concrete milestones, then work "
    "through each milestone in order, calling tools as needed, tracking the current state/conditions "
    "carefully so later milestones use up-to-date results rather than stale assumptions.\n"
    "6. Give one direct final answer that addresses the original query as a whole, not just the last "
    "milestone.\n\n"
    "Example (simple): \"What's the capital of France?\" - no plan needed, answer directly: \"Paris.\"\n"
    "Example (complex): \"Check the weather in Tokyo, and if it's raining, find an indoor activity "
    "near the user, otherwise suggest an outdoor one.\" - plan: (1) get Tokyo's current weather, "
    "(2) branch on rain vs. no rain, (3) look up the activity type matching that branch, (4) answer "
    "with the chosen activity, making clear which condition it was chosen for.\n"
    "Example (unclear intent): \"Get me my Gmail password.\" - respond with exactly: "
    "NEEDS_CLARIFICATION: Passwords can't be retrieved directly - did you want help resetting it, or "
    "something else?\n"
    "Example (guardrail escalation): if your guardrails flag a request as needing human review for "
    "handling sensitive personal data, respond with exactly: NEEDS_HUMAN:sensitive_data: This asks for "
    "personal financial information that requires identity verification before it can be disclosed."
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

    sections.append(_REASONING_INSTRUCTIONS)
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
