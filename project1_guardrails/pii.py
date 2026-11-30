"""PII detection, reversible tokenization vault, and output scrubbing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from project1_guardrails.models import Action, GuardrailStageResult, PIIMode, Severity


def _passes_luhn(digits: str) -> bool:
    """Validate credit-card candidates with Luhn checksum to avoid false positives."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(frozen=True)
class PIIPattern:
    entity_type: str
    pattern: re.Pattern[str]
    validator: str | None = None  # optional extra validation hook


_PII_PATTERNS: list[PIIPattern] = [
    PIIPattern(
        entity_type="EMAIL",
        pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    PIIPattern(
        entity_type="SSN",
        pattern=re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    ),
    PIIPattern(
        entity_type="CREDIT_CARD",
        pattern=re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        validator="luhn",
    ),
    PIIPattern(
        entity_type="API_KEY",
        pattern=re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b"),
    ),
    PIIPattern(
        entity_type="PHONE",
        pattern=re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
    ),
    PIIPattern(
        entity_type="IP_ADDRESS",
        pattern=re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b"
        ),
    ),
]


@dataclass
class PIIVault:
    """Per-turn mapping between reversible placeholders (<EMAIL_1>) and original values."""

    token_to_value: dict[str, str] = field(default_factory=dict)
    value_to_token: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def get_or_create_token(self, entity_type: str, original_value: str) -> str:
        if original_value in self.value_to_token:
            return self.value_to_token[original_value]
        idx = self.counters.get(entity_type, 0) + 1
        self.counters[entity_type] = idx
        token = f"<{entity_type}_{idx}>"
        self.token_to_value[token] = original_value
        self.value_to_token[original_value] = token
        return token

    def restore(self, text: str) -> str:
        restored = text
        for token, original in self.token_to_value.items():
            restored = restored.replace(token, original)
        return restored


def mask_pii(
    text: str,
    mode: PIIMode = PIIMode.TOKENIZE,
    vault: PIIVault | None = None,
    stage_name: str = "pii_masking_input",
) -> tuple[str, PIIVault, GuardrailStageResult]:
    """Detect and mask PII in text. Never blocks; transforms safely and logs counts."""
    active_vault = vault if vault is not None else PIIVault()
    masked = text
    detected_counts: dict[str, int] = {}

    for spec in _PII_PATTERNS:
        def _replace(match: re.Match[str], entity: str = spec.entity_type, validator: str | None = spec.validator) -> str:
            raw_val = match.group(0)
            if validator == "luhn":
                digits = re.sub(r"[ -]", "", raw_val)
                if not _passes_luhn(digits):
                    return raw_val

            detected_counts[entity] = detected_counts.get(entity, 0) + 1
            if mode == PIIMode.REDACT:
                return f"[REDACTED_{entity}]"
            return active_vault.get_or_create_token(entity, raw_val)

        masked = spec.pattern.sub(_replace, masked)

    total_found = sum(detected_counts.values())
    reasons = (
        [f"Masked {total_found} PII item(s): {detected_counts}"]
        if total_found > 0
        else []
    )

    return masked, active_vault, GuardrailStageResult(
        stage=stage_name,
        passed=True,
        action=Action.TRANSFORM if total_found > 0 else Action.ALLOW,
        severity=Severity.MEDIUM if total_found > 0 else Severity.NONE,
        reasons=reasons,
        metadata={"counts": detected_counts, "mode": mode.value},
    )

