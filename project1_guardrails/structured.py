"""Structured output extraction, Pydantic schema validation, and repair prompt builder."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from project1_guardrails.models import Action, GuardrailStageResult, Severity

ModelT = TypeVar("ModelT", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_payload(raw_text: str) -> str:
    """Extract JSON object/array from raw LLM output (handles markdown fences and prose)."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]
    return text


def validate_structured_output(
    raw_output: str,
    schema: type[ModelT],
    attempt: int = 1,
) -> tuple[ModelT | None, str | None, GuardrailStageResult]:
    """Parse and validate raw output against a Pydantic model.

    Returns (parsed_model, repair_instruction_if_failed, stage_result).
    """
    candidate = extract_json_payload(raw_output)
    try:
        parsed_json = json.loads(candidate)
    except json.JSONDecodeError as exc:
        err_msg = f"Invalid JSON syntax at line {exc.lineno} col {exc.colno}: {exc.msg}"
        repair = build_repair_prompt(schema, err_msg, raw_output)
        return None, repair, GuardrailStageResult(
            stage=f"structured_validation:attempt_{attempt}",
            passed=False,
            action=Action.RETRY,
            severity=Severity.MEDIUM,
            reasons=[err_msg],
            metadata={"attempt": attempt, "error_type": "json_decode"},
        )

    try:
        model_instance = schema.model_validate(parsed_json)
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(p) for p in err['loc']) or 'root'}: {err['msg']}"
            for err in exc.errors()
        ]
        err_summary = "; ".join(errors)
        repair = build_repair_prompt(schema, err_summary, raw_output)
        return None, repair, GuardrailStageResult(
            stage=f"structured_validation:attempt_{attempt}",
            passed=False,
            action=Action.RETRY,
            severity=Severity.MEDIUM,
            reasons=errors,
            metadata={"attempt": attempt, "error_type": "schema_validation"},
        )

    return model_instance, None, GuardrailStageResult(
        stage=f"structured_validation:attempt_{attempt}",
        passed=True,
        action=Action.ALLOW,
        severity=Severity.NONE,
        metadata={"attempt": attempt, "schema": schema.__name__},
    )


def build_schema_instruction(schema: type[BaseModel]) -> str:
    """Create a system/format instruction describing the expected JSON schema."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return (
        "Respond ONLY with a single valid JSON object matching this exact JSON Schema "
        "(no markdown fences, no commentary):\n"
        f"{schema_json}"
    )


def build_repair_prompt(
    schema: type[BaseModel],
    error_details: str,
    previous_output: str,
) -> str:
    """Generate a targeted correction message when structured output fails validation."""
    return (
        "Your previous response failed structured output validation.\n"
        f"Validation error(s): {error_details}\n"
        f"Previous output: {previous_output[:400]}\n\n"
        f"Please return ONLY valid JSON matching the {schema.__name__} schema:\n"
        f"{json.dumps(schema.model_json_schema(), indent=2)}"
    )

