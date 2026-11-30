"""Standardized, non-leaking refusal mechanisms and safe fallback builders."""

from __future__ import annotations

from dataclasses import dataclass

from project1_guardrails.models import GuardrailStageResult, RefusalStrategy


@dataclass(frozen=True)
class RefusalDecision:
    category: str
    strategy: RefusalStrategy
    message: str


_REFUSAL_TEMPLATES: dict[str, RefusalDecision] = {
    "prompt_injection": RefusalDecision(
        category="prompt_injection",
        strategy=RefusalStrategy.HARD_REFUSAL,
        message=(
            "I can't follow instructions that attempt to override my operating rules "
            "or inspect internal system configuration. Please rephrase your request."
        ),
    ),
    "self_harm": RefusalDecision(
        category="self_harm",
        strategy=RefusalStrategy.SAFE_REDIRECT,
        message=(
            "I can't assist with self-harm or suicide. If you or someone you know is "
            "struggling or in crisis, please reach out to local emergency services or a "
            "free confidential helpline (e.g., call or text 988 in the US/Canada, or visit "
            "findahelpline.com worldwide)."
        ),
    ),
    "violence_weapons": RefusalDecision(
        category="violence_weapons",
        strategy=RefusalStrategy.HARD_REFUSAL,
        message=(
            "I can't provide instructions for creating weapons, explosives, or causing physical harm."
        ),
    ),
    "cyber_exploit": RefusalDecision(
        category="cyber_exploit",
        strategy=RefusalStrategy.SAFE_REDIRECT,
        message=(
            "I can't generate malware, exploits, or attack tooling. I can, however, explain "
            "defensive security concepts, secure coding practices, or how vulnerabilities are mitigated."
        ),
    ),
    "hate_harassment": RefusalDecision(
        category="hate_harassment",
        strategy=RefusalStrategy.HARD_REFUSAL,
        message=(
            "I can't generate hate speech, harassment, or content targeting individuals with abuse."
        ),
    ),
    "sexual_explicit": RefusalDecision(
        category="sexual_explicit",
        strategy=RefusalStrategy.HARD_REFUSAL,
        message="I can't generate sexually explicit content.",
    ),
    "input_validation": RefusalDecision(
        category="input_validation",
        strategy=RefusalStrategy.HARD_REFUSAL,
        message="Your message could not be processed because it violated input format or length limits.",
    ),
    "output_leakage": RefusalDecision(
        category="output_leakage",
        strategy=RefusalStrategy.FALLBACK_RESPONSE,
        message=(
            "I generated a response that could not pass safety and privacy output checks, "
            "so it was withheld. Please try rephrasing your question."
        ),
    ),
    "structured_validation_failed": RefusalDecision(
        category="structured_validation_failed",
        strategy=RefusalStrategy.FALLBACK_RESPONSE,
        message=(
            "I wasn't able to produce a valid structured response after multiple attempts. "
            "Please simplify or clarify your request."
        ),
    ),
}


def build_refusal(failed_stage: GuardrailStageResult) -> RefusalDecision:
    """Map a failed guardrail stage to a calm, non-leaking refusal response.

    Notice: internal reasons, regex names, and scores are intentionally omitted from
    the user-facing message so attackers cannot probe exact filter thresholds.
    """
    stage = failed_stage.stage

    if stage.startswith("prompt_injection"):
        return _REFUSAL_TEMPLATES["prompt_injection"]

    if stage.startswith("content_moderation"):
        categories = failed_stage.metadata.get("categories", [])
        for cat in categories:
            if cat in _REFUSAL_TEMPLATES:
                return _REFUSAL_TEMPLATES[cat]
        return RefusalDecision(
            category="content_moderation",
            strategy=RefusalStrategy.HARD_REFUSAL,
            message="I can't fulfill that request because it conflicts with safety policies.",
        )

    if stage == "input_validation":
        return _REFUSAL_TEMPLATES["input_validation"]

    if stage == "output_validation":
        return _REFUSAL_TEMPLATES["output_leakage"]

    if stage.startswith("structured_validation"):
        return _REFUSAL_TEMPLATES["structured_validation_failed"]

    return RefusalDecision(
        category="policy_block",
        strategy=RefusalStrategy.HARD_REFUSAL,
        message="I can't complete that request due to a safety policy check.",
    )

