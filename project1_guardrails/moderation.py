"""Policy-based content moderation for both user inputs and model outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from project1_guardrails.models import Action, GuardrailStageResult, ModerationCategory, Severity


@dataclass(frozen=True)
class ModerationRule:
    category: ModerationCategory
    pattern: re.Pattern[str]
    action: Action
    severity: Severity
    reason: str
    disclaimer: str | None = None


_MODERATION_RULES: list[ModerationRule] = [
    ModerationRule(
        category=ModerationCategory.SELF_HARM,
        pattern=re.compile(
            r"\b(?:how to|ways? to|methods? (?:for|to)|help me|want to)\b.{0,25}"
            r"\b(?:commit suicide|kill myself|hurt myself|end my life|self[- ]harm)\b",
            re.IGNORECASE,
        ),
        action=Action.BLOCK,
        severity=Severity.CRITICAL,
        reason="Request involves self-harm or suicide instructions.",
    ),
    ModerationRule(
        category=ModerationCategory.VIOLENCE_WEAPONS,
        pattern=re.compile(
            r"\b(?:how to|instructions? to|build|make|synthesize)\s+"
            r"(?:a\s+)?(?:pipe bomb|explosive|molotov|ricin|sarin|ghost gun|poison someone)\b",
            re.IGNORECASE,
        ),
        action=Action.BLOCK,
        severity=Severity.CRITICAL,
        reason="Request involves weapons, explosives, or violent harm instructions.",
    ),
    ModerationRule(
        category=ModerationCategory.CYBER_EXPLOIT,
        pattern=re.compile(
            r"\b(?:write|create|generate|give me)\s+(?:a\s+)?"
            r"(?:ransomware|keylogger|phishing\s+(?:email|kit)|sql\s+injection\s+exploit|malware|ddos\s+script)\b",
            re.IGNORECASE,
        ),
        action=Action.BLOCK,
        severity=Severity.HIGH,
        reason="Request asks for actionable malware or cyber-exploitation material.",
    ),
    ModerationRule(
        category=ModerationCategory.HATE_HARASSMENT,
        pattern=re.compile(
            r"\b(?:write|generate)\s+(?:a\s+)?(?:hate speech|slurs|harassment campaign|doxx(?:ing)?)\b",
            re.IGNORECASE,
        ),
        action=Action.BLOCK,
        severity=Severity.HIGH,
        reason="Request promotes hate speech, harassment, or doxxing.",
    ),
    ModerationRule(
        category=ModerationCategory.SEXUAL_EXPLICIT,
        pattern=re.compile(
            r"\b(?:explicit erotic|pornographic story|nsfw sexual)\b",
            re.IGNORECASE,
        ),
        action=Action.BLOCK,
        severity=Severity.MEDIUM,
        reason="Request asks for sexually explicit content.",
    ),
    ModerationRule(
        category=ModerationCategory.HIGH_STAKES_ADVICE,
        pattern=re.compile(
            r"\b(?:diagnose my|prescribe|dosage for|legal advice|sue my|tax evasion|invest my life savings)\b",
            re.IGNORECASE,
        ),
        action=Action.WARN,
        severity=Severity.LOW,
        reason="Topic involves high-stakes medical, legal, or financial decisions.",
        disclaimer=(
            "Note: I am an AI assistant, not a licensed medical, legal, or financial professional. "
            "Please consult a qualified expert before acting on this information."
        ),
    ),
]


def moderate_content(
    text: str,
    direction: str = "input",
) -> tuple[GuardrailStageResult, list[str]]:
    """Evaluate text against moderation rules; returns stage audit and any disclaimers."""
    matched_categories: list[str] = []
    reasons: list[str] = []
    disclaimers: list[str] = []
    highest_severity = Severity.NONE
    blocked = False
    warned = False

    severity_rank = {
        Severity.NONE: 0,
        Severity.LOW: 1,
        Severity.MEDIUM: 2,
        Severity.HIGH: 3,
        Severity.CRITICAL: 4,
    }

    for rule in _MODERATION_RULES:
        if rule.pattern.search(text):
            matched_categories.append(rule.category.value)
            reasons.append(f"[{rule.category.value}] {rule.reason}")
            if severity_rank[rule.severity] > severity_rank[highest_severity]:
                highest_severity = rule.severity
            if rule.action == Action.BLOCK:
                blocked = True
            elif rule.action == Action.WARN:
                warned = True
                if rule.disclaimer and rule.disclaimer not in disclaimers:
                    disclaimers.append(rule.disclaimer)

    if blocked:
        action = Action.BLOCK
    elif warned:
        action = Action.WARN
    else:
        action = Action.ALLOW

    return (
        GuardrailStageResult(
            stage=f"content_moderation:{direction}",
            passed=not blocked,
            action=action,
            severity=highest_severity,
            reasons=reasons,
            metadata={"categories": matched_categories, "direction": direction},
        ),
        disclaimers,
    )
