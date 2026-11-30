"""Evaluation runner and multi-version (model x prompt) comparison engine."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Sequence

from project2_agent_eval.agent import ToolUsingAgent
from project2_agent_eval.evaluators import evaluate_case
from project2_agent_eval.models import (
    CaseEvalResult,
    GoldenDataset,
    VariantComparison,
    VariantSummary,
)


def evaluate_variant(
    agent: ToolUsingAgent,
    dataset: GoldenDataset,
    model_version: str,
    prompt_version: str,
) -> VariantSummary:
    """Run an entire GoldenDataset against one (model_version, prompt_version) pair."""
    case_results: list[CaseEvalResult] = []
    cat_totals: dict[str, int] = defaultdict(int)
    cat_passes: dict[str, int] = defaultdict(int)

    for case in dataset.cases:
        run = agent.run(
            query=case.user_query,
            model_version=model_version,
            prompt_version=prompt_version,
        )
        ev = evaluate_case(case, run)
        case_results.append(ev)

        cat_totals[case.category] += 1
        if ev.passed:
            cat_passes[case.category] += 1

        if run.trace_id:
            agent.tracer.log_eval_feedback(
                run_id=run.trace_id,
                scores={
                    "tool_selection": (ev.tool_selection.score, ev.tool_selection.reason),
                    "tool_arguments": (ev.tool_arguments.score, ev.tool_arguments.reason),
                    "final_answer": (ev.final_answer.score, ev.final_answer.reason),
                    "composite": (ev.composite_score, f"passed={ev.passed}"),
                },
            )

    n = len(case_results) or 1
    passed_cases = sum(1 for r in case_results if r.passed)
    category_pass_rates = {
        cat: round(cat_passes[cat] / total, 4) for cat, total in sorted(cat_totals.items())
    }

    variant_id = f"{model_version}__{prompt_version}"
    return VariantSummary(
        variant_id=variant_id,
        model_version=model_version,
        prompt_version=prompt_version,
        total_cases=len(case_results),
        passed_cases=passed_cases,
        pass_rate=round(passed_cases / n, 4),
        avg_composite_score=round(sum(r.composite_score for r in case_results) / n, 4),
        avg_tool_selection_score=round(sum(r.tool_selection.score for r in case_results) / n, 4),
        avg_tool_arguments_score=round(sum(r.tool_arguments.score for r in case_results) / n, 4),
        avg_final_answer_score=round(sum(r.final_answer.score for r in case_results) / n, 4),
        avg_latency_ms=round(sum(r.run.total_latency_ms for r in case_results) / n, 3),
        category_pass_rates=category_pass_rates,
        case_results=case_results,
    )


def compare_variants(
    agent: ToolUsingAgent,
    dataset: GoldenDataset,
    variants: Sequence[tuple[str, str]],
) -> VariantComparison:
    """Evaluate multiple (model_version, prompt_version) pairs and compute deltas vs baseline."""
    if not variants:
        raise ValueError("At least one (model_version, prompt_version) variant is required.")

    summaries = [
        evaluate_variant(agent, dataset, model_version=m, prompt_version=p)
        for m, p in variants
    ]
    baseline = summaries[0]
    baseline_by_case = {r.case_id: r for r in baseline.case_results}

    deltas: dict[str, dict[str, object]] = {}
    for summary in summaries[1:]:
        improvements: list[str] = []
        regressions: list[str] = []
        for r in summary.case_results:
            base_r = baseline_by_case.get(r.case_id)
            if base_r is None:
                continue
            if not base_r.passed and r.passed:
                improvements.append(r.case_id)
            elif base_r.passed and not r.passed:
                regressions.append(r.case_id)

        deltas[summary.variant_id] = {
            "pass_rate_delta": round(summary.pass_rate - baseline.pass_rate, 4),
            "composite_delta": round(summary.avg_composite_score - baseline.avg_composite_score, 4),
            "tool_selection_delta": round(
                summary.avg_tool_selection_score - baseline.avg_tool_selection_score, 4
            ),
            "tool_arguments_delta": round(
                summary.avg_tool_arguments_score - baseline.avg_tool_arguments_score, 4
            ),
            "final_answer_delta": round(
                summary.avg_final_answer_score - baseline.avg_final_answer_score, 4
            ),
            "improvements": improvements,
            "regressions": regressions,
        }

    return VariantComparison(
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        generated_at=datetime.now(timezone.utc),
        baseline_variant_id=baseline.variant_id,
        variants=summaries,
        deltas_vs_baseline=deltas,
    )

