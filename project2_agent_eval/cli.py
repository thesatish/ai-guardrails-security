"""CLI for running Project 2 evaluations, comparing versions, and inspecting LangSmith traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from project2_agent_eval.agent import OllamaToolAgentLLM, SimulatedAgentLLM, ToolUsingAgent
from project2_agent_eval.dataset import (
    build_default_golden_dataset,
    save_dataset_json,
    sync_dataset_to_langsmith,
)
from project2_agent_eval.report import render_markdown_report, save_reports
from project2_agent_eval.runner import compare_variants
from project2_agent_eval.tracing import LangSmithTracer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project 2: AI Agent Evaluation System")
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Evaluate live local Ollama model(s) instead of SimulatedAgentLLM.",
    )
    parser.add_argument(
        "--model",
        default="qwen3:4b",
        help="Ollama model name when --ollama is set (default: qwen3:4b).",
    )
    parser.add_argument(
        "--save-dataset",
        default="project2_agent_eval/data/golden_dataset.json",
        help="Path to write the golden dataset JSON snapshot.",
    )
    parser.add_argument(
        "--report-dir",
        default="project2_agent_eval/reports",
        help="Directory for Markdown & JSON evaluation reports.",
    )
    parser.add_argument(
        "--trace-file",
        default="project2_agent_eval/runs/traces.jsonl",
        help="Path for local LangSmith RunTree JSONL traces.",
    )
    parser.add_argument(
        "--sync-langsmith",
        action="store_true",
        help="Also upload the golden dataset to LangSmith Cloud (requires LANGSMITH_API_KEY).",
    )
    args = parser.parse_args(argv)

    dataset = build_default_golden_dataset()
    ds_path = save_dataset_json(dataset, args.save_dataset)

    if args.sync_langsmith:
        sync_res = sync_dataset_to_langsmith(dataset)
        print(f"Synced golden dataset to LangSmith: {sync_res}")

    trace_path = Path(args.trace_file)
    if trace_path.exists():
        trace_path.unlink()  # Start a clean trace log per CLI benchmark run

    tracer = LangSmithTracer(local_trace_path=trace_path)
    if args.ollama:
        llm = OllamaToolAgentLLM()
        variants = [(args.model, "prompt-v1"), (args.model, "prompt-v2")]
    else:
        llm = SimulatedAgentLLM()
        variants = [
            ("model-v1", "prompt-v1"),
            ("model-v1", "prompt-v2"),
            ("model-v2", "prompt-v2"),
        ]

    agent = ToolUsingAgent(llm=llm, tracer=tracer)
    comparison = compare_variants(agent, dataset, variants=variants)
    md_path, json_path = save_reports(comparison, output_dir=args.report_dir)

    print(render_markdown_report(comparison))
    print(f"Golden dataset saved : {ds_path}")
    print(f"Markdown report saved: {md_path}")
    print(f"JSON report saved    : {json_path}")
    print(f"LangSmith traces     : {trace_path} ({len(tracer.recorded_trees)} RunTrees)")

    # Print one sample RunTree structure so learners can see the span hierarchy immediately
    if tracer.recorded_trees:
        sample = tracer._serialize_tree(tracer.recorded_trees[-1])
        child_summary = [f"{c['name']} ({c['run_type']})" for c in sample["child_runs"]]
        print(f"Sample RunTree spans : {sample['name']} -> {child_summary}")
        print(f"Cloud upload active  : {tracer.cloud_enabled}")
        print(f"Sample trace ID      : {json.dumps(sample['id'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

