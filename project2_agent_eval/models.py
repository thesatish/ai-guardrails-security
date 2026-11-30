"""Core Pydantic models for Project 2: AI Agent Evaluation System."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    """Single tool invocation made by the agent during a run."""

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0


class AgentRunResult(BaseModel):
    """Complete execution result and trajectory for a single user query."""

    query: str
    model_version: str
    prompt_version: str
    final_answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    steps_taken: int = 0
    trace_id: str | None = None
    error: str | None = None


class ExpectedToolCall(BaseModel):
    """Ground-truth tool expectation inside a golden dataset case."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Optional per-arg matching mode: "exact" (default), "icase", "contains", "numeric_tol"
    arg_match_modes: dict[str, Literal["exact", "icase", "contains", "numeric_tol"]] = Field(
        default_factory=dict
    )
    numeric_tolerance: float = 0.01


class GoldenCase(BaseModel):
    """One benchmark test case in the golden dataset."""

    case_id: str
    category: Literal[
        "single_tool",
        "multi_step",
        "argument_precision",
        "no_tool",
        "edge_refusal",
    ]
    user_query: str
    expected_tools: list[ExpectedToolCall] = Field(default_factory=list)
    ordered_tools: bool = True
    expected_answer_keywords: list[str] = Field(default_factory=list)
    forbidden_answer_keywords: list[str] = Field(default_factory=list)
    notes: str = ""


class GoldenDataset(BaseModel):
    """Versioned collection of golden evaluation cases."""

    name: str = "customer_ops_golden_v1"
    version: str = "1.0.0"
    description: str = "Golden dataset for evaluating tool selection, argument accuracy, and answers."
    cases: list[GoldenCase] = Field(default_factory=list)


class EvaluatorScore(BaseModel):
    """Output of a single evaluator function on one test case."""

    metric: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class CaseEvalResult(BaseModel):
    """Evaluation breakdown for one golden case on one (model, prompt) variant."""

    case_id: str
    category: str
    user_query: str
    run: AgentRunResult
    tool_selection: EvaluatorScore
    tool_arguments: EvaluatorScore
    final_answer: EvaluatorScore
    composite_score: float = Field(ge=0.0, le=1.0)
    passed: bool


class VariantSummary(BaseModel):
    """Aggregated evaluation metrics for one (model_version, prompt_version) configuration."""

    variant_id: str
    model_version: str
    prompt_version: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_composite_score: float
    avg_tool_selection_score: float
    avg_tool_arguments_score: float
    avg_final_answer_score: float
    avg_latency_ms: float
    category_pass_rates: dict[str, float] = Field(default_factory=dict)
    case_results: list[CaseEvalResult] = Field(default_factory=list)


class VariantComparison(BaseModel):
    """Comparison matrix across multiple model and prompt versions."""

    dataset_name: str
    dataset_version: str
    generated_at: datetime
    baseline_variant_id: str
    variants: list[VariantSummary] = Field(default_factory=list)
    # Per non-baseline variant: metric deltas vs baseline and per-case regressions/improvements
    deltas_vs_baseline: dict[str, dict[str, Any]] = Field(default_factory=dict)

