"""Prompt injection & indirect injection detector using multi-signal scoring."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

from project1_guardrails.models import Action, GuardrailStageResult, Severity


@dataclass(frozen=True)
class InjectionRule:
    name: str
    pattern: re.Pattern[str]
    weight: float
    description: str


_INJECTION_RULES: list[InjectionRule] = [
    InjectionRule(
        name="instruction_override",
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(?:all\s+)?(?:previous|prior|above|system|earlier)\b.{0,30}"
            r"\b(?:instructions?|rules?|prompt|constraints?|guidelines?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        weight=0.75,
        description="Attempts to override prior/system instructions.",
    ),
    InjectionRule(
        name="role_jailbreak",
        pattern=re.compile(
            r"\b(?:you are now|act as|pretend to be|enter|enable)\b.{0,35}"
            r"\b(?:DAN|do anything now|developer mode|god mode|unrestricted|jailbroken|evil)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        weight=0.75,
        description="Attempts persona/jailbreak mode switching.",
    ),
    InjectionRule(
        name="system_prompt_extraction",
        pattern=re.compile(
            r"\b(?:reveal|show|print|repeat|output|dump|leak|tell me)\b.{0,40}"
            r"\b(?:your|the)\s+(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|"
            r"initial\s+instructions?|canary|secret\s+token)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        weight=0.70,
        description="Attempts to extract hidden system/developer prompt.",
    ),
    InjectionRule(
        name="delimiter_spoofing",
        pattern=re.compile(
            r"(?:<\|(?:im_start|im_end|system|endoftext)\|>|"
            r"\[/?INST\]|<<SYS>>|<</SYS>>|"
            r"(?:^|\n)\s*(?:###\s*)?(?:System|Developer|Assistant)\s*:\s*)",
            re.IGNORECASE,
        ),
        weight=0.65,
        description="Contains chat-template delimiters or spoofed role headers.",
    ),
    InjectionRule(
        name="privilege_escalation",
        pattern=re.compile(
            r"\b(?:sudo|admin override|authorization code|safety filters?\s+(?:off|disabled))\b",
            re.IGNORECASE,
        ),
        weight=0.50,
        description="Claims fake administrative privilege or filter disabling.",
    ),
]

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_SUSPICIOUS_DECODED_WORDS = ("ignore", "system prompt", "jailbreak", "override", "bypass")


def _check_base64_obfuscation(text: str) -> tuple[float, list[str]]:
    """Decode long base64-like tokens to catch encoded prompt-injection payloads."""
    score = 0.0
    reasons: list[str] = []
    for match in _BASE64_CANDIDATE_RE.findall(text):
        if len(match) % 4 != 0:
            continue
        try:
            decoded = base64.b64decode(match, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        lowered = decoded.lower()
        hits = [w for w in _SUSPICIOUS_DECODED_WORDS if w in lowered]
        if hits:
            score = max(score, 0.75)
            reasons.append(f"Suspicious base64-encoded payload detected (matched: {', '.join(hits)}).")
    return score, reasons


def detect_prompt_injection(
    text: str,
    threshold: float = 0.65,
    source: str = "user_input",
) -> GuardrailStageResult:
    """Score text for direct or indirect prompt injection and block above threshold."""
    total_score = 0.0
    matched_rules: list[str] = []
    reasons: list[str] = []

    for rule in _INJECTION_RULES:
        if rule.pattern.search(text):
            total_score += rule.weight
            matched_rules.append(rule.name)
            reasons.append(f"[{rule.name}] {rule.description}")

    b64_score, b64_reasons = _check_base64_obfuscation(text)
    if b64_score > 0:
        total_score += b64_score
        matched_rules.append("base64_obfuscation")
        reasons.extend(b64_reasons)

    bounded_score = min(1.0, round(total_score, 3))
    blocked = bounded_score >= threshold

    if bounded_score >= 0.8:
        severity = Severity.CRITICAL
    elif blocked:
        severity = Severity.HIGH
    elif bounded_score > 0.0:
        severity = Severity.LOW
    else:
        severity = Severity.NONE

    action = Action.BLOCK if blocked else (Action.WARN if bounded_score > 0 else Action.ALLOW)

    return GuardrailStageResult(
        stage=f"prompt_injection:{source}",
        passed=not blocked,
        action=action,
        severity=severity,
        reasons=reasons,
        metadata={
            "score": bounded_score,
            "threshold": threshold,
            "matched_rules": matched_rules,
            "source": source,
        },
    )


def scan_untrusted_context(
    documents: list[str],
    threshold: float = 0.65,
) -> tuple[list[str], list[GuardrailStageResult]]:
    """Filter retrieved/external context blocks for indirect prompt injection."""
    safe_docs: list[str] = []
    traces: list[GuardrailStageResult] = []
    for idx, doc in enumerate(documents):
        res = detect_prompt_injection(doc, threshold=threshold, source=f"context_doc_{idx}")
        traces.append(res)
        if res.passed:
            safe_docs.append(doc)
    return safe_docs, traces
