"""Evaluators for tool selection, tool arguments, and final answers."""

from __future__ import annotations

from collections import Counter
from typing import Any

from project2_agent_eval.models import (
    AgentRunResult,
    CaseEvalResult,
    EvaluatorScore,
    ExpectedToolCall,
    GoldenCase,
    ToolCallRecord,
)


def evaluate_tool_selection(case: GoldenCase, run: AgentRunResult) -> EvaluatorScore:
    """Evaluate whether the agent selected the right tools (and in the right order)."""
    expected_names = [t.tool_name for t in case.expected_tools]
    actual_names = [t.tool_name for t in run.tool_calls]

    if not expected_names:
        passed = len(actual_names) == 0
        return EvaluatorScore(
            metric="tool_selection",
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=(
                "Correctly answered without calling tools."
                if passed
                else f"Over-called tools {actual_names} when none were expected."
            ),
            details={
                "expected_tools": expected_names,
                "actual_tools": actual_names,
                "extra_tools": actual_names,
            },
        )

    exp_counts = Counter(expected_names)
    act_counts = Counter(actual_names)
    true_positives = sum((exp_counts & act_counts).values())

    precision = true_positives / len(actual_names) if actual_names else 0.0
    recall = true_positives / len(expected_names)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    order_matched = actual_names == expected_names
    if case.ordered_tools:
        order_score = 1.0 if order_matched else 0.0
        score = round(0.7 * f1 + 0.3 * order_score, 4)
        passed = order_matched
    else:
        score = round(f1, 4)
        passed = exp_counts == act_counts

    missing = list((exp_counts - act_counts).elements())
    extra = list((act_counts - exp_counts).elements())

    if passed:
        reason = f"Matched expected tool trajectory {expected_names}."
    else:
        reason = (
            f"Expected {expected_names} (ordered={case.ordered_tools}), got {actual_names}. "
            f"Missing={missing}, Extra={extra}."
        )

    return EvaluatorScore(
        metric="tool_selection",
        score=score,
        passed=passed,
        reason=reason,
        details={
            "expected_tools": expected_names,
            "actual_tools": actual_names,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "order_matched": order_matched,
            "missing_tools": missing,
            "extra_tools": extra,
        },
    )


def _values_match(
    expected: Any,
    actual: Any,
    mode: str,
    numeric_tol: float,
) -> bool:
    if mode == "numeric_tol":
        try:
            return abs(float(expected) - float(actual)) <= numeric_tol
        except (TypeError, ValueError):
            return False
    if mode == "icase":
        return str(expected).strip().lower() == str(actual).strip().lower()
    if mode == "contains":
        return str(expected).strip().lower() in str(actual).strip().lower()
    return expected == actual


def _pair_tool_calls(
    expected_tools: list[ExpectedToolCall],
    actual_tools: list[ToolCallRecord],
) -> list[tuple[ExpectedToolCall, ToolCallRecord | None]]:
    """Pair each expected tool call with the first unused matching actual tool call."""
    used_indices: set[int] = set()
    pairs: list[tuple[ExpectedToolCall, ToolCallRecord | None]] = []
    for exp in expected_tools:
        matched_record: ToolCallRecord | None = None
        for idx, act in enumerate(actual_tools):
            if idx not in used_indices and act.tool_name == exp.tool_name:
                used_indices.add(idx)
                matched_record = act
                break
        pairs.append((exp, matched_record))
    return pairs


def evaluate_tool_arguments(case: GoldenCase, run: AgentRunResult) -> EvaluatorScore:
    """Evaluate parameter accuracy and schema validity across all expected tool calls."""
    if not case.expected_tools:
        passed = len(run.tool_calls) == 0
        return EvaluatorScore(
            metric="tool_arguments",
            score=1.0 if passed else 0.0,
            passed=passed,
            reason="No tool arguments expected." if passed else "Unexpected tool calls occurred.",
            details={"checked_args": 0},
        )

    pairs = _pair_tool_calls(case.expected_tools, run.tool_calls)
    total_args = 0
    matched_args = 0
    mismatches: list[dict[str, Any]] = []
    schema_errors: list[str] = []

    for exp_call, act_call in pairs:
        if act_call is None:
            arg_count = max(1, len(exp_call.arguments))
            total_args += arg_count
            mismatches.append(
                {
                    "tool": exp_call.tool_name,
                    "issue": "tool_not_called",
                    "expected_args": exp_call.arguments,
                }
            )
            continue

        if act_call.error and "Invalid arguments" in act_call.error:
            schema_errors.append(f"{act_call.tool_name}: {act_call.error}")

        if not exp_call.arguments:
            total_args += 1
            if not schema_errors:
                matched_args += 1
            continue

        for key, exp_val in exp_call.arguments.items():
            total_args += 1
            if key not in act_call.arguments:
                mismatches.append(
                    {
                        "tool": exp_call.tool_name,
                        "arg": key,
                        "issue": "missing",
                        "expected": exp_val,
                        "actual": None,
                    }
                )
                continue

            act_val = act_call.arguments[key]
            mode = exp_call.arg_match_modes.get(key, "exact")
            if _values_match(exp_val, act_val, mode=mode, numeric_tol=exp_call.numeric_tolerance):
                matched_args += 1
            else:
                mismatches.append(
                    {
                        "tool": exp_call.tool_name,
                        "arg": key,
                        "issue": "mismatch",
                        "mode": mode,
                        "expected": exp_val,
                        "actual": act_val,
                    }
                )

    score = round(matched_args / total_args, 4) if total_args > 0 else 1.0
    if schema_errors:
        score = round(score * 0.5, 4)
    passed = len(mismatches) == 0 and len(schema_errors) == 0

    reason = (
        f"All {matched_args}/{total_args} expected arguments matched."
        if passed
        else f"Matched {matched_args}/{total_args} arguments; mismatches={mismatches}; schema_errors={schema_errors}"
    )

    return EvaluatorScore(
        metric="tool_arguments",
        score=score,
        passed=passed,
        reason=reason,
        details={
            "matched_args": matched_args,
            "total_args": total_args,
            "mismatches": mismatches,
            "schema_errors": schema_errors,
        },
    )


def evaluate_final_answer(case: GoldenCase, run: AgentRunResult) -> EvaluatorScore:
    """Verify final answer contains required facts and avoids forbidden hallucinations."""
    answer = (run.final_answer or "").strip()
    if not answer or run.error:
        return EvaluatorScore(
            metric="final_answer",
            score=0.0,
            passed=False,
            reason=f"Empty answer or runtime error: {run.error}",
        )

    lowered = answer.lower()
    missing_kw = [kw for kw in case.expected_answer_keywords if kw.lower() not in lowered]
    forbidden_hits = [kw for kw in case.forbidden_answer_keywords if kw.lower() in lowered]

    total_checks = max(1, len(case.expected_answer_keywords) + len(case.forbidden_answer_keywords))
    passed_checks = (
        (len(case.expected_answer_keywords) - len(missing_kw))
        + (len(case.forbidden_answer_keywords) - len(forbidden_hits))
    )
    if not case.expected_answer_keywords and not case.forbidden_answer_keywords:
        passed_checks = 1

    score = round(max(0.0, passed_checks / total_checks), 4)
    passed = len(missing_kw) == 0 and len(forbidden_hits) == 0

    reason = (
        "Final answer satisfied all keyword and safety checks."
        if passed
        else f"Missing keywords={missing_kw}; forbidden keywords present={forbidden_hits}."
    )
    return EvaluatorScore(
        metric="final_answer",
        score=score,
        passed=passed,
        reason=reason,
        details={"missing_keywords": missing_kw, "forbidden_hits": forbidden_hits},
    )


def evaluate_case(case: GoldenCase, run: AgentRunResult) -> CaseEvalResult:
    """Compute full multi-dimensional evaluation for one golden case."""
    sel = evaluate_tool_selection(case, run)
    args = evaluate_tool_arguments(case, run)
    ans = evaluate_final_answer(case, run)
    composite = round(0.40 * sel.score + 0.40 * args.score + 0.20 * ans.score, 4)
    passed = sel.passed and args.passed and ans.passed
    return CaseEvalResult(
        case_id=case.case_id,
        category=case.category,
        user_query=case.user_query,
        run=run,
        tool_selection=sel,
        tool_arguments=args,
        final_answer=ans,
        composite_score=composite,
        passed=passed,
    )

