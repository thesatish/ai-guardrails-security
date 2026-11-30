# Project 2 — AI Agent Evaluation System

A complete, transparent agent evaluation framework covering tool-using agents, golden datasets, multi-dimensional evaluators, model/prompt version comparisons, LangSmith `RunTree` tracing, and automated evaluation reports.

## Components

- **`tools.py`**: Deterministic Customer Ops tools (`lookup_order`, `issue_refund`, `calculate_discount`, `check_inventory`, `escalate_ticket`) with Pydantic parameter validation.
- **`prompts.py`**: Versioned system prompts (`prompt-v1` vs `prompt-v2`) for controlled A/B comparison.
- **`agent.py`**: `ToolUsingAgent` ReAct JSON loop supporting both `SimulatedAgentLLM` (deterministic model/prompt comparison matrix) and `OllamaToolAgentLLM` (live local Ollama).
- **`dataset.py`**: 12-case `GoldenDataset` across 5 categories (`single_tool`, `multi_step`, `argument_precision`, `no_tool`, `edge_refusal`) + JSON & LangSmith dataset export.
- **`evaluators.py`**:
  - `evaluate_tool_selection`: multiset precision, recall, F1, over-calling, and ordered trajectory checks.
  - `evaluate_tool_arguments`: Pydantic schema error detection + exact, case-insensitive, substring, and numeric-tolerance parameter matching.
  - `evaluate_final_answer`: expected keyword presence + forbidden hallucination checks.
- **`tracing.py`**: Built on `langsmith.run_trees.RunTree` (`chain` -> `llm` / `tool` child spans + evaluation feedback). Always saves LangSmith-compatible `RunTree` JSONL traces locally (`runs/traces.jsonl`), and automatically uploads to LangSmith Cloud if `LANGSMITH_API_KEY` is set.
- **`runner.py` & `report.py`**: Runs multi-variant comparisons, tracks improvements/regressions against baseline, and generates Markdown + JSON reports.

## Quick Start

Run the full test suite (Projects 1 + 2):
```bash
.venv/bin/pytest
```

Run the 3-variant comparison benchmark (`model-v1+prompt-v1` vs `model-v1+prompt-v2` vs `model-v2+prompt-v2`):
```bash
.venv/bin/python -m project2_agent_eval.cli
```

Compare `prompt-v1` vs `prompt-v2` on your local Ollama `qwen3:4b` model:
```bash
.venv/bin/python -m project2_agent_eval.cli --ollama --model qwen3:4b
```

