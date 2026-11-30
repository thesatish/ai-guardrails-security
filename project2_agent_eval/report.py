"""Markdown & JSON evaluation report generator for Project 2."""

from __future__ import annotations

from pathlib import Path

from project2_agent_eval.models import VariantComparison


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _signed_pct(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100:.1f}%"


def render_markdown_report(comparison: VariantComparison) -> str:
    """Render a comprehensive human-readable Markdown evaluation report."""
    lines: list[str] = [
        f"# Agent Evaluation Report — `{comparison.dataset_name}` (v{comparison.dataset_version})",
        "",
        f"- **Generated at (UTC):** {comparison.generated_at.isoformat()}",
        f"- **Baseline variant:** `{comparison.baseline_variant_id}`",
        "",
        "## 1. Variant Scoreboard",
        "",
        "| Variant | Pass Rate | Composite | Tool Selection | Tool Arguments | Final Answer | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for v in comparison.variants:
        lines.append(
            f"| `{v.variant_id}` | {_pct(v.pass_rate)} ({v.passed_cases}/{v.total_cases}) "
            f"| {v.avg_composite_score:.3f} | {v.avg_tool_selection_score:.3f} "
            f"| {v.avg_tool_arguments_score:.3f} | {v.avg_final_answer_score:.3f} "
            f"| {v.avg_latency_ms:.2f} ms |"
        )

    if comparison.deltas_vs_baseline:
        lines.extend(
            [
                "",
                f"## 2. Deltas vs Baseline (`{comparison.baseline_variant_id}`)",
                "",
                "| Variant | Pass Rate Δ | Tool Selection Δ | Tool Arguments Δ | Improved Cases | Regressed Cases |",
                "|---|---:|---:|---:|---|---|",
            ]
        )
        for vid, d in comparison.deltas_vs_baseline.items():
            imp = ", ".join(d["improvements"]) or "—"
            reg = ", ".join(d["regressions"]) or "—"
            lines.append(
                f"| `{vid}` | {_signed_pct(d['pass_rate_delta'])} "
                f"| {d['tool_selection_delta']:+.3f} | {d['tool_arguments_delta']:+.3f} "
                f"| {imp} | {reg} |"
            )

    # Category Breakdown
    all_categories = sorted(
        {cat for v in comparison.variants for cat in v.category_pass_rates}
    )
    if all_categories:
        lines.extend(["", "## 3. Category Pass Rates", ""])
        header = "| Category | " + " | ".join(f"`{v.variant_id}`" for v in comparison.variants) + " |"
        sep = "|---|" + "|".join("---:" for _ in comparison.variants) + "|"
        lines.extend([header, sep])
        for cat in all_categories:
            row = f"| {cat} | " + " | ".join(
                _pct(v.category_pass_rates.get(cat, 0.0)) for v in comparison.variants
            ) + " |"
            lines.append(row)

    # Detailed Failure Diagnostics per variant
    lines.extend(["", "## 4. Failure Diagnostics", ""])
    for v in comparison.variants:
        failures = [r for r in v.case_results if not r.passed]
        lines.append(f"### `{v.variant_id}` ({len(failures)} failing case(s))")
        if not failures:
            lines.append("- All golden cases passed.")
        else:
            for r in failures:
                lines.append(
                    f"- **`{r.case_id}`** ({r.category}, composite={r.composite_score:.2f}, trace=`{r.run.trace_id}`)"
                )
                if not r.tool_selection.passed:
                    lines.append(f"  - Tool Selection: {r.tool_selection.reason}")
                if not r.tool_arguments.passed:
                    lines.append(f"  - Tool Arguments: {r.tool_arguments.reason}")
                if not r.final_answer.passed:
                    lines.append(f"  - Final Answer: {r.final_answer.reason}")
        lines.append("")

    return "\n".join(lines)


def save_reports(
    comparison: VariantComparison,
    output_dir: str | Path = "project2_agent_eval/reports",
) -> tuple[Path, Path]:
    """Write both Markdown and JSON evaluation reports to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "eval_report.md"
    json_path = out / "eval_report.json"

    md_path.write_text(render_markdown_report(comparison), encoding="utf-8")
    json_path.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path

