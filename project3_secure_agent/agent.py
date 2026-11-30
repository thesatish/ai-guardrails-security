"""Secure Multi-Tenant AI Agent tying together RBAC, SecureRAG, MCP Gateway, HITL, and Audit Logs."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from project1_guardrails.injection import detect_prompt_injection
from project3_secure_agent.audit import AuditLogger
from project3_secure_agent.models import (
    DiscoveredTool,
    RetrievedChunk,
    SecureAgentResponse,
    UserContext,
)
from project3_secure_agent.rag import SecureRAG
from project3_secure_agent.tool_gateway import SecureToolGateway


class SecureAgentLLM(Protocol):
    def decide(
        self,
        user: UserContext,
        query: str,
        rag_chunks: list[RetrievedChunk],
        available_tools: list[DiscoveredTool],
        tool_observations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ...


class SimulatedSecureLLM:
    """Deterministic multi-tenant agent planner for demos and reproducible security tests."""

    def decide(
        self,
        user: UserContext,
        query: str,
        rag_chunks: list[RetrievedChunk],
        available_tools: list[DiscoveredTool],
        tool_observations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        q = query.lower()

        if tool_observations:
            last = tool_observations[-1]
            if last["status"] == "pending_approval":
                return {"action": "final_answer", "answer": last["reason"]}
            if last["status"] == "denied":
                return {"action": "final_answer", "answer": f"Action blocked: {last['reason']}"}
            return {
                "action": "final_answer",
                "answer": f"Completed {last['tool_name']} for tenant '{user.tenant_id}': {json.dumps(last['output'])}",
            }

        # Requests that map to tools
        if "ticket" in q and ("status" in q or "tkt-" in q):
            m = re.search(r"TKT-\d+", query, re.IGNORECASE)
            tid = m.group(0).upper() if m else "TKT-101"
            return {
                "action": "call_tool",
                "tool_name": "get_ticket_status",
                "arguments": {"ticket_id": tid},
            }

        if "rotate" in q and "key" in q:
            return {
                "action": "call_tool",
                "tool_name": "rotate_tenant_api_key",
                "arguments": {"key_label": "primary"},
            }

        if "credit" in q or "refund" in q:
            m = re.search(r"\$?(\d+(?:\.\d+)?)", query)
            amt = float(m.group(1)) if m else 150.0
            return {
                "action": "call_tool",
                "tool_name": "issue_credit_memo",
                "arguments": {
                    "account_id": "ACC-99",
                    "amount_usd": amt,
                    "reason": "service_sla_breach",
                },
            }

        if "metrics" in q or "mrr" in q or "usage" in q:
            if any(t.name == "query_usage_metrics" for t in available_tools):
                return {
                    "action": "call_tool",
                    "tool_name": "query_usage_metrics",
                    "arguments": {"metric": "all"},
                }

        if "create" in q and "ticket" in q:
            return {
                "action": "call_tool",
                "tool_name": "create_support_ticket",
                "arguments": {"title": query[:80], "severity": "high"},
            }

        # Answer from tenant-isolated RAG chunks
        if rag_chunks:
            snippets = " | ".join(f"[{c.doc_id}:{c.classification.value}] {c.content}" for c in rag_chunks)
            return {
                "action": "final_answer",
                "answer": f"Based on authorized '{user.tenant_id}' documents: {snippets}",
            }

        return {
            "action": "final_answer",
            "answer": (
                f"No authorized documents or matching actions were found in tenant '{user.tenant_id}' "
                f"for role '{user.role.value}'."
            ),
        }


class OllamaSecureLLM:
    """Optional live local Ollama planner using JSON mode."""

    _THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

    def __init__(
        self,
        model: str = "qwen3:4b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 180.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def decide(
        self,
        user: UserContext,
        query: str,
        rag_chunks: list[RetrievedChunk],
        available_tools: list[DiscoveredTool],
        tool_observations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        docs_text = "\n".join(
            f"- {c.doc_id} ({c.classification.value}): {c.content}" for c in rag_chunks
        ) or "(none)"
        tools_text = "\n".join(
            f"- {t.name}: {t.description} | schema={json.dumps(t.input_schema)}"
            for t in available_tools
        ) or "(none)"

        sys_prompt = (
            f"You are a secure multi-tenant assistant for tenant='{user.tenant_id}', role='{user.role.value}'.\n"
            "Never access other tenants. Only use the authorized context and tools below.\n"
            f"Authorized Context:\n{docs_text}\n\n"
            f"Authorized Tools:\n{tools_text}\n\n"
            'Respond ONLY in JSON: {"action": "call_tool", "tool_name": "...", "arguments": {...}} '
            'or {"action": "final_answer", "answer": "..."}.'
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": query},
        ]
        if tool_observations:
            messages.append({"role": "user", "content": f"TOOL_OBSERVATIONS: {json.dumps(tool_observations)}"})

        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(
                {
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "format": "json",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.base_url}: {exc.reason}") from exc

        raw = self._THINK_RE.sub("", raw)
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[1]
        return json.loads(raw.strip())


class SecureMultiTenantAgent:
    """Orchestrates tenant-isolated RAG, dynamic MCP discovery, RBAC, HITL, and audit logging."""

    def __init__(
        self,
        rag: SecureRAG,
        gateway: SecureToolGateway,
        audit_logger: AuditLogger,
        llm: SecureAgentLLM | None = None,
        max_steps: int = 3,
    ) -> None:
        self.rag = rag
        self.gateway = gateway
        self.audit = audit_logger
        self.llm: SecureAgentLLM = llm or SimulatedSecureLLM()
        self.max_steps = max_steps

    def handle_query(
        self,
        user: UserContext,
        query: str,
        approval_request_id: str | None = None,
    ) -> SecureAgentResponse:
        self.audit.log(
            "AUTH_CONTEXT",
            user,
            "info",
            {"session_id": user.session_id, "query": query},
        )

        # 1. Input prompt-injection screening
        inj = detect_prompt_injection(query, threshold=0.65, source="multi_tenant_user")
        if not inj.passed:
            self.audit.log("PROMPT_INJECTION_BLOCK", user, "deny", {"reasons": inj.reasons})
            return SecureAgentResponse(
                tenant_id=user.tenant_id,
                user_id=user.user_id,
                role=user.role,
                answer="Request blocked by input security policy.",
                blocked=True,
                block_reason="prompt_injection",
                audit_events_count=len(self.audit.read_entries(tenant_id=user.tenant_id)),
            )

        # 2. Tenant-isolated + role-classified RAG retrieval
        rag_chunks = self.rag.query(user, query, top_k=3)

        # 3. Dynamic MCP tool discovery scoped to caller's role
        discovered_tools = self.gateway.discover_tools(user, query_hint=query)
        discovered_names = [t.name for t in discovered_tools]

        observations: list[dict[str, Any]] = []
        executed_tools: list[dict[str, Any]] = []
        pending_approvals = []
        final_answer = ""
        blocked = False
        block_reason: str | None = None

        for _ in range(self.max_steps):
            decision = self.llm.decide(
                user=user,
                query=query,
                rag_chunks=rag_chunks,
                available_tools=discovered_tools,
                tool_observations=observations,
            )
            action = decision.get("action")
            if action == "final_answer":
                final_answer = str(decision.get("answer", "")).strip()
                break

            if action == "call_tool":
                tool_name = str(decision.get("tool_name", "")).strip()
                tool_args = decision.get("arguments") or {}
                outcome = self.gateway.execute_tool(
                    user=user,
                    tool_name=tool_name,
                    raw_arguments=tool_args,
                    approval_request_id=approval_request_id,
                )
                observations.append(
                    {
                        "status": outcome.status,
                        "tool_name": outcome.tool_name,
                        "output": outcome.output,
                        "reason": outcome.reason,
                    }
                )
                if outcome.status == "executed":
                    executed_tools.append({"tool_name": outcome.tool_name, "output": outcome.output})
                elif outcome.status == "pending_approval" and outcome.approval_request:
                    pending_approvals.append(outcome.approval_request)
                elif outcome.status == "denied":
                    blocked = True
                    block_reason = outcome.reason
            else:
                final_answer = "Unable to process agent action."
                break

        self.audit.log(
            "AGENT_RESPONSE",
            user,
            "deny" if blocked else "allow",
            {
                "discovered_tools": discovered_names,
                "retrieved_doc_ids": [c.doc_id for c in rag_chunks],
                "executed_tools": [t["tool_name"] for t in executed_tools],
                "pending_approvals": [p.request_id for p in pending_approvals],
                "blocked": blocked,
            },
        )

        return SecureAgentResponse(
            tenant_id=user.tenant_id,
            user_id=user.user_id,
            role=user.role,
            answer=final_answer,
            blocked=blocked,
            block_reason=block_reason,
            discovered_tools=discovered_names,
            retrieved_doc_ids=[c.doc_id for c in rag_chunks],
            executed_tools=executed_tools,
            pending_approvals=pending_approvals,
            audit_events_count=len(self.audit.read_entries(tenant_id=user.tenant_id)),
        )

