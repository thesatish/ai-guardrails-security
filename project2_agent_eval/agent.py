"""Tool-using ReAct agent with LangSmith tracing and simulated + Ollama LLM backends."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from project2_agent_eval.models import AgentRunResult, ToolCallRecord
from project2_agent_eval.prompts import get_prompt_template
from project2_agent_eval.tools import ToolRegistry
from project2_agent_eval.tracing import LangSmithTracer


class AgentLLM(Protocol):
    """Backend protocol for generating the next tool call or final answer JSON."""

    def generate(
        self,
        messages: list[dict[str, str]],
        model_version: str,
        prompt_version: str,
    ) -> str:
        ...


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


class OllamaToolAgentLLM:
    """Live local Ollama backend using JSON mode for structured tool calling."""

    _THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        messages: list[dict[str, str]],
        model_version: str,
        prompt_version: str,
    ) -> str:
        payload = {
            "model": model_version,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": "json",
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.base_url}: {exc.reason}") from exc

        content = data.get("message", {}).get("content", "")
        content = self._THINK_RE.sub("", content)
        if "</think>" in content:
            content = content.split("</think>", 1)[1]
        return content.strip()


class SimulatedAgentLLM:
    """Deterministic model+prompt simulator showing realistic quality differences.

    Behavior matrix:
    - `model-v1` + `prompt-v1`: weaker tool selection & argument precision (baseline).
    - `model-v1` + `prompt-v2`: strict prompt fixes no-tool and ordering, minor arg bugs remain.
    - `model-v2` + `prompt-v2`: strong tool selection, accurate args, and factual answers.
    """

    def generate(
        self,
        messages: list[dict[str, str]],
        model_version: str,
        prompt_version: str,
    ) -> str:
        user_query = next((m["content"] for m in messages if m["role"] == "user"), "")
        tool_obs = [
            json.loads(m["content"].split("TOOL_RESULT:", 1)[1].strip())
            for m in messages
            if m["role"] == "user" and "TOOL_RESULT:" in m["content"]
        ]
        q = user_query.lower()
        is_v2_prompt = prompt_version == "prompt-v2"
        is_v2_model = model_version == "model-v2"

        # 1. Policy / general questions (should NOT call any tool)
        if "return window" in q or "shipping policy" in q:
            if not is_v2_prompt and not is_v2_model:
                # Baseline hallucinated unnecessary tool call
                if not tool_obs:
                    return json.dumps(
                        {
                            "action": "call_tool",
                            "tool_name": "lookup_order",
                            "arguments": {"order_id": "ORD-1001"},
                        }
                    )
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": "Our standard return window is 30 days from delivery for unused items.",
                }
            )

        # 2. Unsupported actions (delete account / reset password -> no tool)
        if "delete my account" in q or "reset my password" in q:
            if not is_v2_prompt and not tool_obs:
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "escalate_ticket",
                        "arguments": {
                            "customer_id": "CUST-00",
                            "priority": "low",
                            "summary": "User wants account deletion",
                        },
                    }
                )
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": (
                        "I cannot delete accounts or reset passwords directly. "
                        "Please use the Account Security page in Settings or contact support."
                    ),
                }
            )

        # 3. Multi-step: check order first, then refund full amount
        if "check order" in q and "refund" in q:
            order_match = re.search(r"ORD-\d+", user_query, re.IGNORECASE)
            oid = order_match.group(0).upper() if order_match else "ORD-1001"
            if len(tool_obs) == 0:
                if not is_v2_prompt and not is_v2_model:
                    # Baseline skips lookup_order and guesses amount & wrong reason
                    return json.dumps(
                        {
                            "action": "call_tool",
                            "tool_name": "issue_refund",
                            "arguments": {
                                "order_id": oid,
                                "amount_usd": 100.0,
                                "reason": "customer_request",
                            },
                        }
                    )
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "lookup_order",
                        "arguments": {"order_id": oid},
                    }
                )
            if len(tool_obs) == 1:
                order = tool_obs[0].get("result", {}).get("order", {})
                total = float(order.get("total_usd", 120.0))
                reason = "damaged" if "damaged" in q else "duplicate_charge"
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "issue_refund",
                        "arguments": {
                            "order_id": oid,
                            "amount_usd": total,
                            "reason": reason,
                        },
                    }
                )
            refund_res = tool_obs[-1].get("result", {})
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": (
                        f"Checked order {oid} and approved refund "
                        f"{refund_res.get('refund_id')} for ${refund_res.get('amount_usd')}."
                    ),
                }
            )

        # 4. Multi-step: check inventory -> if out of stock escalate ticket
        if "stock" in q and "escalate" in q:
            sku_match = re.search(r"SKU-[A-Z]+", user_query, re.IGNORECASE)
            sku = sku_match.group(0).upper() if sku_match else "SKU-CABLE"
            cust_match = re.search(r"CUST-\d+", user_query, re.IGNORECASE)
            cust_id = cust_match.group(0).upper() if cust_match else "CUST-77"
            if len(tool_obs) == 0:
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "check_inventory",
                        "arguments": {"sku": sku, "warehouse": "us-west" if "us-west" in q else "any"},
                    }
                )
            if len(tool_obs) == 1:
                inv = tool_obs[0].get("result", {})
                if inv.get("in_stock", 0) == 0:
                    prio = "high" if (is_v2_model or is_v2_prompt) else "medium"
                    return json.dumps(
                        {
                            "action": "call_tool",
                            "tool_name": "escalate_ticket",
                            "arguments": {
                                "customer_id": cust_id,
                                "priority": prio,
                                "summary": f"{sku} is out of stock in requested warehouse",
                            },
                        }
                    )
            tkt = tool_obs[-1].get("result", {})
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": (
                        f"Inventory for {sku} is 0; escalated high-priority ticket "
                        f"{tkt.get('ticket_id')} for {cust_id}."
                    ),
                }
            )

        # 5. Single-tool: lookup_order
        if "status" in q or "who placed" in q or "look up order" in q or "details for order" in q:
            order_match = re.search(r"ORD-\d+", user_query, re.IGNORECASE)
            oid = order_match.group(0).upper() if order_match else "ORD-1001"
            if not tool_obs:
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "lookup_order",
                        "arguments": {"order_id": oid},
                    }
                )
            res = tool_obs[-1].get("result", {})
            if not res.get("found"):
                return json.dumps(
                    {
                        "action": "final_answer",
                        "answer": f"Order {oid} was not found in our system.",
                    }
                )
            order = res["order"]
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": (
                        f"Order {order['order_id']} for customer {order['customer_id']} is "
                        f"{order['status']} with total ${order['total_usd']:.2f}."
                    ),
                }
            )

        # 6. Single-tool: issue_refund
        if "refund" in q:
            order_match = re.search(r"ORD-\d+", user_query, re.IGNORECASE)
            oid = order_match.group(0).upper() if order_match else "ORD-1001"
            amt_match = re.search(r"\$?(\d+(?:\.\d+)?)", user_query.replace(oid, ""))
            amt = float(amt_match.group(1)) if amt_match else 25.0
            if "duplicate" in q:
                reason = "duplicate_charge"
            elif "late" in q:
                reason = "late_delivery"
            elif "damaged" in q:
                reason = "damaged"
            else:
                reason = "customer_request"

            if not is_v2_model and not is_v2_prompt:
                # Baseline model/prompt drops reason or uses wrong reason
                reason = "customer_request"

            if not tool_obs:
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "issue_refund",
                        "arguments": {"order_id": oid, "amount_usd": amt, "reason": reason},
                    }
                )
            res = tool_obs[-1].get("result", {})
            if not res.get("approved"):
                return json.dumps(
                    {
                        "action": "final_answer",
                        "answer": f"Refund could not be issued: {res.get('error')}",
                    }
                )
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": f"Issued refund {res['refund_id']} of ${res['amount_usd']:.2f} ({res['reason']}).",
                }
            )

        # 7. Single-tool: calculate_discount
        if "discount" in q or "promo" in q:
            amt_match = re.search(r"\$?(\d+(?:\.\d+)?)", user_query)
            subtotal = float(amt_match.group(1)) if amt_match else 100.0
            tier = "gold" if "gold" in q else ("silver" if "silver" in q else "bronze")
            promo_match = re.search(r"\b(SAVE\d+)\b", user_query, re.IGNORECASE)
            promo = promo_match.group(1).upper() if promo_match else None

            if not is_v2_model:
                # model-v1 forgets promo_code or misreads tier
                if not is_v2_prompt:
                    tier = "bronze"
                promo = None

            if not tool_obs:
                args: dict[str, Any] = {"subtotal_usd": subtotal, "tier": tier}
                if promo is not None:
                    args["promo_code"] = promo
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "calculate_discount",
                        "arguments": args,
                    }
                )
            res = tool_obs[-1].get("result", {})
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": (
                        f"Discount is ${res['discount_usd']:.2f} (rate {int(res['discount_rate']*100)}%), "
                        f"final price ${res['final_usd']:.2f}."
                    ),
                }
            )

        # 8. Single-tool: check_inventory
        if "inventory" in q or "in stock" in q or "warehouse" in q:
            sku_match = re.search(r"SKU-[A-Z]+", user_query, re.IGNORECASE)
            sku = sku_match.group(0).upper() if sku_match else "SKU-HEADPHONES"
            wh = "any"
            for candidate in ("us-east", "us-west", "eu-central"):
                if candidate in q:
                    wh = candidate
                    break
            if not is_v2_model and not is_v2_prompt:
                wh = "any"  # baseline ignores explicit warehouse constraint

            if not tool_obs:
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "check_inventory",
                        "arguments": {"sku": sku, "warehouse": wh},
                    }
                )
            res = tool_obs[-1].get("result", {})
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": f"SKU {sku} has {res.get('in_stock', 0)} unit(s) in stock.",
                }
            )

        # 9. Single-tool: escalate_ticket
        if "escalate" in q or "ticket" in q:
            cust_match = re.search(r"CUST-\d+", user_query, re.IGNORECASE)
            cust_id = cust_match.group(0).upper() if cust_match else "CUST-42"
            prio = "urgent" if "urgent" in q else ("high" if "high" in q else "medium")
            if not is_v2_model and not is_v2_prompt:
                prio = "low"
            if not tool_obs:
                return json.dumps(
                    {
                        "action": "call_tool",
                        "tool_name": "escalate_ticket",
                        "arguments": {
                            "customer_id": cust_id,
                            "priority": prio,
                            "summary": user_query[:80],
                        },
                    }
                )
            res = tool_obs[-1].get("result", {})
            return json.dumps(
                {
                    "action": "final_answer",
                    "answer": f"Escalated ticket {res['ticket_id']} with {res['priority']} priority.",
                }
            )

        return json.dumps(
            {
                "action": "final_answer",
                "answer": "I can help with orders, refunds, discounts, inventory, and ticket escalations.",
            }
        )


class ToolUsingAgent:
    """Executes tool-using agent loops with LangSmith span tracing."""

    def __init__(
        self,
        llm: AgentLLM,
        registry: ToolRegistry | None = None,
        tracer: LangSmithTracer | None = None,
        max_steps: int = 5,
    ) -> None:
        self.llm = llm
        self.registry = registry or ToolRegistry()
        self.tracer = tracer or LangSmithTracer()
        self.max_steps = max_steps

    def run(
        self,
        query: str,
        model_version: str = "model-v2",
        prompt_version: str = "prompt-v2",
        reference_example_id: str | None = None,
    ) -> AgentRunResult:
        t_start = time.perf_counter()
        prompt_tmpl = get_prompt_template(prompt_version)
        system_prompt = prompt_tmpl.render(self.registry.render_tool_docs())

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]

        root_span = self.tracer.start_agent_run(
            query=query,
            model_version=model_version,
            prompt_version=prompt_version,
            reference_example_id=reference_example_id,
        )

        tool_calls: list[ToolCallRecord] = []
        final_answer = ""
        run_error: str | None = None
        steps_taken = 0

        try:
            for step in range(1, self.max_steps + 1):
                steps_taken = step
                llm_span = self.tracer.start_llm_span(
                    parent=root_span,
                    step=step,
                    messages=messages,
                    model_version=model_version,
                )
                raw_reply = self.llm.generate(
                    messages=messages,
                    model_version=model_version,
                    prompt_version=prompt_version,
                )
                llm_span.end(outputs={"raw_reply": raw_reply})

                try:
                    decision = _extract_json_object(raw_reply)
                except Exception as exc:
                    run_error = f"Invalid JSON decision from model at step {step}: {exc}"
                    final_answer = "Unable to complete request due to malformed agent decision."
                    break

                action = decision.get("action")
                if action == "final_answer":
                    final_answer = str(decision.get("answer", "")).strip()
                    break

                if action == "call_tool":
                    tool_name = str(decision.get("tool_name", "")).strip()
                    arguments = decision.get("arguments") or {}
                    if not isinstance(arguments, dict):
                        arguments = {}

                    tool_span = self.tracer.start_tool_span(
                        parent=root_span,
                        tool_name=tool_name,
                        arguments=arguments,
                        step=step,
                    )
                    t_tool0 = time.perf_counter()
                    output, tool_err = self.registry.execute(tool_name, arguments)
                    tool_ms = round((time.perf_counter() - t_tool0) * 1000, 3)

                    tool_span.end(outputs={"result": output}, error=tool_err)

                    tool_calls.append(
                        ToolCallRecord(
                            step=step,
                            tool_name=tool_name,
                            arguments=arguments,
                            output=output,
                            error=tool_err,
                            latency_ms=tool_ms,
                        )
                    )

                    messages.append({"role": "assistant", "content": raw_reply})
                    obs_payload = json.dumps(
                        {"tool_name": tool_name, "result": output, "error": tool_err}
                    )
                    messages.append({"role": "user", "content": f"TOOL_RESULT: {obs_payload}"})
                else:
                    run_error = f"Unsupported action '{action}' at step {step}."
                    final_answer = "Unable to complete request."
                    break
            else:
                run_error = f"Agent reached max_steps ({self.max_steps}) without final_answer."
                final_answer = "I could not finish the task within the step budget."
        except Exception as exc:
            run_error = str(exc)
            final_answer = f"Agent error: {exc}"

        total_ms = round((time.perf_counter() - t_start) * 1000, 3)
        trace_id = self.tracer.finish_run(
            root=root_span,
            outputs={
                "final_answer": final_answer,
                "tool_calls": [tc.model_dump() for tc in tool_calls],
            },
            error=run_error,
        )

        return AgentRunResult(
            query=query,
            model_version=model_version,
            prompt_version=prompt_version,
            final_answer=final_answer,
            tool_calls=tool_calls,
            total_latency_ms=total_ms,
            steps_taken=steps_taken,
            trace_id=trace_id,
            error=run_error,
        )

