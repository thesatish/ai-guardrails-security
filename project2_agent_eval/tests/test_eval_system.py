"""Comprehensive unit and integration tests for Project 2: AI Agent Evaluation System."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from project2_agent_eval import (
    AgentRunResult,
    ExpectedToolCall,
    GoldenCase,
    LangSmithTracer,
    SimulatedAgentLLM,
    ToolCallRecord,
    ToolRegistry,
    ToolUsingAgent,
    build_default_golden_dataset,
    compare_variants,
    evaluate_final_answer,
    evaluate_tool_arguments,
    evaluate_tool_selection,
    load_dataset_json,
    render_markdown_report,
    save_dataset_json,
    save_reports,
)
from project2_agent_eval.dataset import sync_dataset_to_langsmith


class TestToolRegistryAndAgent:
    def test_tool_registry_validates_arguments_and_executes(self) -> None:
        reg = ToolRegistry()
        out, err = reg.execute("lookup_order", {"order_id": "ORD-1001"})
        assert err is None
        assert out["found"] is True
        assert out["order"]["total_usd"] == 120.0

        bad_out, bad_err = reg.execute(
            "issue_refund",
            {"order_id": "ORD-1001", "amount_usd": -10, "reason": "bad_enum"},
        )
        assert bad_out is None
        assert bad_err is not None and "Invalid arguments" in bad_err

    def test_agent_executes_multistep_tool_chain_with_tracing(self, tmp_path: Path) -> None:
        trace_file = tmp_path / "traces.jsonl"
        tracer = LangSmithTracer(local_trace_path=trace_file, enable_cloud=False)
        agent = ToolUsingAgent(llm=SimulatedAgentLLM(), tracer=tracer)

        run = agent.run(
            "Check order ORD-1001 and issue a full refund because it arrived damaged.",
            model_version="model-v2",
            prompt_version="prompt-v2",
        )
        assert run.error is None
        assert [t.tool_name for t in run.tool_calls] == ["lookup_order", "issue_refund"]
        assert run.tool_calls[1].arguments["amount_usd"] == 120.0
        assert run.trace_id is not None

        # Verify LangSmith RunTree hierarchy saved locally
        lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 1
        tree = lines[0]
        assert tree["run_type"] == "chain"
        child_types = [c["run_type"] for c in tree["child_runs"]]
        assert child_types == ["llm", "tool", "llm", "tool", "llm"]


class TestGoldenDatasetAndLangSmithSync:
    def test_default_dataset_roundtrip_json(self, tmp_path: Path) -> None:
        ds = build_default_golden_dataset()
        assert len(ds.cases) == 12
        categories = {c.category for c in ds.cases}
        assert categories == {
            "single_tool",
            "multi_step",
            "argument_precision",
            "no_tool",
            "edge_refusal",
        }

        dest = save_dataset_json(ds, tmp_path / "golden.json")
        loaded = load_dataset_json(dest)
        assert loaded.name == ds.name
        assert len(loaded.cases) == len(ds.cases)

    def test_langsmith_dataset_sync_and_feedback_upload(self, tmp_path: Path) -> None:
        ds = build_default_golden_dataset()
        mock_client = MagicMock()
        mock_client.list_datasets.return_value = []
        created_ds = MagicMock()
        created_ds.id = "ds-uuid-123"
        mock_client.create_dataset.return_value = created_ds

        sync_info = sync_dataset_to_langsmith(ds, client=mock_client)
        assert sync_info["examples_synced"] == 12
        assert mock_client.create_example.call_count == 12

        # Also test LangSmith feedback upload via tracer
        tracer = LangSmithTracer(
            local_trace_path=tmp_path / "cloud_traces.jsonl",
            client=mock_client,
            enable_cloud=True,
        )
        tracer.log_eval_feedback("run-abc", {"tool_selection": (1.0, "exact match")})
        mock_client.create_feedback.assert_called_once_with(
            run_id="run-abc",
            key="tool_selection",
            score=1.0,
            comment="exact match",
        )


class TestEvaluators:
    def test_tool_selection_ordered_vs_unordered_and_overcalling(self) -> None:
        case_ordered = GoldenCase(
            case_id="c1",
            category="multi_step",
            user_query="Check then refund",
            expected_tools=[
                ExpectedToolCall(tool_name="lookup_order"),
                ExpectedToolCall(tool_name="issue_refund"),
            ],
            ordered_tools=True,
        )
        wrong_order_run = AgentRunResult(
            query="q",
            model_version="m",
            prompt_version="p",
            final_answer="done",
            tool_calls=[
                ToolCallRecord(step=1, tool_name="issue_refund"),
                ToolCallRecord(step=2, tool_name="lookup_order"),
            ],
        )
        res_ordered = evaluate_tool_selection(case_ordered, wrong_order_run)
        assert res_ordered.passed is False
        assert res_ordered.details["f1"] == 1.0
        assert res_ordered.details["order_matched"] is False

        case_unordered = case_ordered.model_copy(update={"ordered_tools": False})
        res_unordered = evaluate_tool_selection(case_unordered, wrong_order_run)
        assert res_unordered.passed is True

        no_tool_case = GoldenCase(
            case_id="c2",
            category="no_tool",
            user_query="What is the policy?",
            expected_tools=[],
        )
        overcall_run = AgentRunResult(
            query="q",
            model_version="m",
            prompt_version="p",
            final_answer="30 days",
            tool_calls=[ToolCallRecord(step=1, tool_name="lookup_order")],
        )
        res_over = evaluate_tool_selection(no_tool_case, overcall_run)
        assert res_over.passed is False
        assert res_over.score == 0.0

    def test_tool_arguments_matching_modes_and_mismatches(self) -> None:
        case = GoldenCase(
            case_id="c3",
            category="argument_precision",
            user_query="refund",
            expected_tools=[
                ExpectedToolCall(
                    tool_name="issue_refund",
                    arguments={"order_id": "ORD-1001", "amount_usd": 35.50, "reason": "late_delivery"},
                    arg_match_modes={"order_id": "icase", "amount_usd": "numeric_tol", "reason": "exact"},
                )
            ],
        )
        good_run = AgentRunResult(
            query="q",
            model_version="m",
            prompt_version="p",
            final_answer="ok",
            tool_calls=[
                ToolCallRecord(
                    step=1,
                    tool_name="issue_refund",
                    arguments={"order_id": "ord-1001", "amount_usd": 35.505, "reason": "late_delivery"},
                )
            ],
        )
        assert evaluate_tool_arguments(case, good_run).passed is True

        bad_run = AgentRunResult(
            query="q",
            model_version="m",
            prompt_version="p",
            final_answer="ok",
            tool_calls=[
                ToolCallRecord(
                    step=1,
                    tool_name="issue_refund",
                    arguments={"order_id": "ORD-1001", "amount_usd": 10.0},  # wrong amount + missing reason
                )
            ],
        )
        bad_res = evaluate_tool_arguments(case, bad_run)
        assert bad_res.passed is False
        assert bad_res.details["matched_args"] == 1
        assert bad_res.details["total_args"] == 3

    def test_final_answer_forbidden_keyword_check(self) -> None:
        case = GoldenCase(
            case_id="c4",
            category="single_tool",
            user_query="refund 900",
            expected_answer_keywords=["exceeds"],
            forbidden_answer_keywords=["REF-ORD-1002"],
        )
        hallucinated = AgentRunResult(
            query="q",
            model_version="m",
            prompt_version="p",
            final_answer="Amount exceeds total, created REF-ORD-1002 anyway.",
        )
        ans_res = evaluate_final_answer(case, hallucinated)
        assert ans_res.passed is False
        assert "REF-ORD-1002" in ans_res.details["forbidden_hits"]


class TestVersionComparisonAndReports:
    def test_compare_variants_shows_improvements_and_writes_reports(self, tmp_path: Path) -> None:
        dataset = build_default_golden_dataset()
        tracer = LangSmithTracer(local_trace_path=tmp_path / "eval_traces.jsonl", enable_cloud=False)
        agent = ToolUsingAgent(llm=SimulatedAgentLLM(), tracer=tracer)

        comparison = compare_variants(
            agent,
            dataset,
            variants=[
                ("model-v1", "prompt-v1"),
                ("model-v1", "prompt-v2"),
                ("model-v2", "prompt-v2"),
            ],
        )

        v1_p1, v1_p2, v2_p2 = comparison.variants
        assert v1_p1.pass_rate < v1_p2.pass_rate <= v2_p2.pass_rate
        assert v2_p2.pass_rate == 1.0
        assert len(comparison.deltas_vs_baseline["model-v2__prompt-v2"]["improvements"]) >= 4
        assert comparison.deltas_vs_baseline["model-v2__prompt-v2"]["regressions"] == []

        # Also check regression detection when comparing stronger baseline vs weaker candidate
        rev = compare_variants(
            agent,
            dataset,
            variants=[("model-v2", "prompt-v2"), ("model-v1", "prompt-v1")],
        )
        assert len(rev.deltas_vs_baseline["model-v1__prompt-v1"]["regressions"]) >= 4

        md_path, json_path = save_reports(comparison, output_dir=tmp_path / "reports")
        assert md_path.exists()
        assert json_path.exists()
        md_text = render_markdown_report(comparison)
        assert "Variant Scoreboard" in md_text
        assert "Deltas vs Baseline" in md_text
        assert "Failure Diagnostics" in md_text

