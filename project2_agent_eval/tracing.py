"""LangSmith tracing integration with automatic local RunTree JSONL persistence.

How this works:
- Every agent run constructs a real `langsmith.run_trees.RunTree` hierarchy:
    agent_run (chain)
      ├── llm_step_1 (llm)
      ├── tool:lookup_order (tool)
      ├── llm_step_2 (llm)
      └── ...
- Local traces are ALWAYS saved to `local_trace_path` (JSONL) so you can inspect
  full LangSmith RunTree payloads offline without requiring an API key.
- When `LANGSMITH_API_KEY` (or an explicit `langsmith.Client`) is configured, runs and
  evaluation feedback scores are also posted to LangSmith Cloud.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from langsmith import Client
from langsmith.run_trees import RunTree


class LangSmithTracer:
    """Dual local + LangSmith Cloud tracer built on `langsmith.run_trees.RunTree`."""

    def __init__(
        self,
        project_name: str = "project2-agent-eval",
        local_trace_path: str | Path = "project2_agent_eval/runs/traces.jsonl",
        client: Client | None = None,
        enable_cloud: bool | None = None,
    ) -> None:
        self.project_name = project_name
        self.local_trace_path = Path(local_trace_path)
        self.local_trace_path.parent.mkdir(parents=True, exist_ok=True)

        has_key = bool(os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY"))
        self.cloud_enabled = enable_cloud if enable_cloud is not None else (client is not None or has_key)
        self.client: Client | None = client
        if self.cloud_enabled and self.client is None:
            self.client = Client()

        self.recorded_trees: list[RunTree] = []

    def start_agent_run(
        self,
        query: str,
        model_version: str,
        prompt_version: str,
        reference_example_id: str | None = None,
    ) -> RunTree:
        """Create the root `chain` RunTree for one agent execution."""
        return RunTree(
            name="tool_using_agent",
            run_type="chain",
            inputs={"query": query},
            session_name=self.project_name,
            tags=[f"model:{model_version}", f"prompt:{prompt_version}"],
            extra={
                "metadata": {
                    "model_version": model_version,
                    "prompt_version": prompt_version,
                }
            },
            reference_example_id=reference_example_id,
            ls_client=self.client,
        )

    def start_llm_span(
        self,
        parent: RunTree,
        step: int,
        messages: list[dict[str, str]],
        model_version: str,
    ) -> RunTree:
        return parent.create_child(
            name=f"llm_step_{step}",
            run_type="llm",
            inputs={"messages": messages},
            extra={"metadata": {"model_version": model_version, "step": step}},
        )

    def start_tool_span(
        self,
        parent: RunTree,
        tool_name: str,
        arguments: dict[str, Any],
        step: int,
    ) -> RunTree:
        return parent.create_child(
            name=f"tool:{tool_name}",
            run_type="tool",
            inputs={"tool_name": tool_name, "arguments": arguments},
            extra={"metadata": {"step": step}},
        )

    def finish_run(
        self,
        root: RunTree,
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> str:
        """Finalize root RunTree, save locally as JSONL, and post to LangSmith if enabled."""
        root.end(outputs=outputs, error=error)
        self.recorded_trees.append(root)
        self._write_local_jsonl(root)

        if self.cloud_enabled and self.client is not None:
            # Post root + child spans to LangSmith Cloud
            self._post_tree_to_cloud(root)

        return str(root.id)

    def log_eval_feedback(
        self,
        run_id: str,
        scores: dict[str, tuple[float, str]],
    ) -> None:
        """Attach evaluation feedback keys (e.g., tool_selection, tool_arguments) to a trace."""
        record = {
            "event": "feedback",
            "run_id": run_id,
            "scores": {k: {"score": v[0], "comment": v[1]} for k, v in scores.items()},
        }
        with self.local_trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        if self.cloud_enabled and self.client is not None:
            for key, (score, comment) in scores.items():
                self.client.create_feedback(
                    run_id=run_id,
                    key=key,
                    score=score,
                    comment=comment,
                )

    def _post_tree_to_cloud(self, root: RunTree) -> None:
        root.post()
        for child in root.child_runs:
            child.post()

    def _serialize_tree(self, node: RunTree) -> dict[str, Any]:
        return {
            "id": str(node.id),
            "parent_run_id": str(node.parent_run_id) if node.parent_run_id else None,
            "name": node.name,
            "run_type": node.run_type,
            "session_name": node.session_name,
            "tags": node.tags,
            "start_time": node.start_time.isoformat() if node.start_time else None,
            "end_time": node.end_time.isoformat() if node.end_time else None,
            "inputs": node.inputs,
            "outputs": node.outputs,
            "error": node.error,
            "extra": node.extra,
            "child_runs": [self._serialize_tree(c) for c in node.child_runs],
        }

    def _write_local_jsonl(self, root: RunTree) -> None:
        payload = {"event": "run_tree", **self._serialize_tree(root)}
        with self.local_trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")

