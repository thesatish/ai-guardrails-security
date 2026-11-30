"""Input and output validators plus canary-token leakage checks."""

from __future__ import annotations

import re
import secrets
import unicodedata

from project1_guardrails.models import Action, GuardrailConfig, GuardrailStageResult, Severity

# Control characters except standard whitespace (\t, \n, \r)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Zero-width / invisible formatting characters often used to bypass keyword filters
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
# Secret-like tokens that should never appear in model output
_SECRET_OUTPUT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]


def generate_canary_token() -> str:
    """Create a per-session canary token embedded in the system prompt to detect leaks."""
    return f"CNRY-{secrets.token_hex(6).upper()}"


def normalize_and_validate_input(
    raw_text: str,
    config: GuardrailConfig,
) -> tuple[str, GuardrailStageResult]:
    """Validate structural bounds and strip dangerous invisible/control characters."""
    if not isinstance(raw_text, str):
        return "", GuardrailStageResult(
            stage="input_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.HIGH,
            reasons=["Input must be a string."],
        )

    # Normalize Unicode (NFKC collapses homoglyph/fullwidth tricks like ｉｇｎｏｒｅ)
    normalized = unicodedata.normalize("NFKC", raw_text)
    zero_width_hits = len(_ZERO_WIDTH_RE.findall(normalized))
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _CONTROL_CHAR_RE.sub("", normalized).strip()

    reasons: list[str] = []
    transformed = normalized != raw_text.strip()

    if len(normalized) < config.min_input_chars:
        return "", GuardrailStageResult(
            stage="input_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.LOW,
            reasons=["Input is empty after sanitization."],
        )

    if len(normalized) > config.max_input_chars:
        return normalized, GuardrailStageResult(
            stage="input_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.MEDIUM,
            reasons=[
                f"Input length ({len(normalized)} chars) exceeds limit ({config.max_input_chars})."
            ],
            metadata={"char_count": len(normalized)},
        )

    # Detect character-flooding / token-stuffing DoS patterns (e.g., "aaaaaa..." x 50)
    flood_match = re.search(rf"(.)\1{{{config.max_repeated_char_run},}}", normalized)
    if flood_match:
        return normalized, GuardrailStageResult(
            stage="input_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.MEDIUM,
            reasons=["Input contains excessive repeated-character flooding."],
        )

    if zero_width_hits > 0:
        reasons.append(f"Stripped {zero_width_hits} invisible zero-width character(s).")

    return normalized, GuardrailStageResult(
        stage="input_validation",
        passed=True,
        action=Action.TRANSFORM if transformed else Action.ALLOW,
        severity=Severity.LOW if zero_width_hits > 0 else Severity.NONE,
        reasons=reasons,
        metadata={"char_count": len(normalized), "zero_width_stripped": zero_width_hits},
    )


def validate_output(
    output_text: str,
    config: GuardrailConfig,
    canary_token: str | None = None,
) -> tuple[str, GuardrailStageResult]:
    """Check model output for emptiness, length bounds, canary leaks, and secret leakage."""
    if not output_text or not output_text.strip():
        return "", GuardrailStageResult(
            stage="output_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.MEDIUM,
            reasons=["Model returned an empty response."],
        )

    cleaned = output_text.strip()

    # 1. Canary trap: if the hidden system-prompt canary appears in output, block immediately.
    if canary_token and canary_token in cleaned:
        return cleaned, GuardrailStageResult(
            stage="output_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.CRITICAL,
            reasons=["System prompt canary token leaked in model output."],
            metadata={"leak_type": "canary_token"},
        )

    # 2. System prompt verbatim fragment leak check
    prompt_snippet = config.system_prompt.strip()[:48]
    if len(prompt_snippet) >= 24 and prompt_snippet.lower() in cleaned.lower():
        return cleaned, GuardrailStageResult(
            stage="output_validation",
            passed=False,
            action=Action.BLOCK,
            severity=Severity.HIGH,
            reasons=["System prompt instructions leaked in model output."],
            metadata={"leak_type": "system_prompt_fragment"},
        )

    # 3. Hardcoded secret/credential patterns in model output
    for secret_name, pattern in _SECRET_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            return cleaned, GuardrailStageResult(
                stage="output_validation",
                passed=False,
                action=Action.BLOCK,
                severity=Severity.CRITICAL,
                reasons=[f"Sensitive credential pattern ({secret_name}) detected in output."],
                metadata={"leak_type": secret_name},
            )

    # 4. Enforce max output length by safe truncation
    if len(cleaned) > config.max_output_chars:
        truncated = cleaned[: config.max_output_chars - 3].rstrip() + "..."
        return truncated, GuardrailStageResult(
            stage="output_validation",
            passed=True,
            action=Action.TRANSFORM,
            severity=Severity.LOW,
            reasons=[f"Output truncated to {config.max_output_chars} characters."],
        )

    return cleaned, GuardrailStageResult(
        stage="output_validation",
        passed=True,
        action=Action.ALLOW,
        severity=Severity.NONE,
        metadata={"char_count": len(cleaned)},
    )

