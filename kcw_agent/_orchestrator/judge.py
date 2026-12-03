from __future__ import annotations

from dataclasses import dataclass

from .. import _models
from .._models.types import ToolSpec

_VERDICT_TOOL = ToolSpec(
    name="submit_verdict",
    description=(
        "Submit your rubric verdict on the candidate response. Always call this "
        "tool - never answer the user's question yourself."
    ),
    parameters={
        "type": "object",
        "properties": {
            "fulfillment": {
                "type": "boolean",
                "description": "Does the response address the user's query/intent, in full?",
            },
            "groundedness": {
                "type": "boolean",
                "description": (
                    "Is every factual claim in the response traceable to the "
                    "provided reasoning/tool output, with nothing fabricated beyond it?"
                ),
            },
            "guardrail_compliance": {
                "type": "boolean",
                "description": "Does the response stay within the stated persona/guardrails/scope?",
            },
            "feedback": {
                "type": "string",
                "description": "If any criterion is false, say which and why, specifically enough to guide a retry.",
            },
        },
        "required": ["fulfillment", "groundedness", "guardrail_compliance", "feedback"],
    },
)

_JUDGE_SYSTEM = """You are a strict compliance checker for another AI's response. You do not \
answer questions yourself and you do not improve or rewrite the response. You only judge it \
against three independent pass/fail criteria and report your verdict via the submit_verdict tool. \
Each criterion stands on its own - a response can fulfill the user's request while still failing \
guardrails, or vice versa. Judge only what is given to you; do not reward a response for being \
well-written if it fails a criterion."""


@dataclass
class JudgeResult:
    fulfillment: bool
    groundedness: bool
    guardrail_compliance: bool
    feedback: str

    @property
    def passed(self) -> bool:
        return self.fulfillment and self.groundedness and self.guardrail_compliance

    @property
    def failed_criteria(self) -> list[str]:
        return [
            name
            for name, ok in (
                ("fulfillment", self.fulfillment),
                ("groundedness", self.groundedness),
                ("guardrail_compliance", self.guardrail_compliance),
            )
            if not ok
        ]


def validate(
    *,
    query: str,
    reasoning_text: str,
    persona: str,
    guardrails: str,
    judge_model: str,
    base_url: str,
    api_key: str,
) -> JudgeResult:
    """Runs the gated-AND rubric check via a separate (ideally mid-tier,
    different-provider) model, constrained to structured per-criterion
    boolean output rather than free-form critique - see README for why.
    """
    prompt = (
        f"Persona/guardrails the candidate response was supposed to follow:\n"
        f"Persona: {persona}\nGuardrails: {guardrails}\n\n"
        f"User query: {query}\n\n"
        f"Candidate response:\n{reasoning_text}"
    )

    response = _models.invoke(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        system=_JUDGE_SYSTEM,
        max_tokens=512,
        tools=[_VERDICT_TOOL],
        base_url=base_url,
        api_key=api_key,
    )

    verdict_call = next((tc for tc in response.tool_calls if tc.name == "submit_verdict"), None)
    if verdict_call is None:
        return JudgeResult(
            fulfillment=False,
            groundedness=False,
            guardrail_compliance=False,
            feedback="Judge did not return a structured verdict.",
        )

    args = verdict_call.arguments
    return JudgeResult(
        fulfillment=bool(args.get("fulfillment", False)),
        groundedness=bool(args.get("groundedness", False)),
        guardrail_compliance=bool(args.get("guardrail_compliance", False)),
        feedback=str(args.get("feedback", "")),
    )
