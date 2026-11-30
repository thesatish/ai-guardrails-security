"""CLI demo showcasing all Project 3 multi-tenant security controls."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from project3_secure_agent.agent import OllamaSecureLLM, SecureMultiTenantAgent, SimulatedSecureLLM
from project3_secure_agent.approval import HumanApprovalManager
from project3_secure_agent.audit import AuditLogger
from project3_secure_agent.auth import SAMPLE_USERS
from project3_secure_agent.mcp_client import InProcessMCPBackend, StdioMCPBackend
from project3_secure_agent.rag import SecureRAG, build_sample_knowledge_base
from project3_secure_agent.tool_gateway import SecureToolGateway


def run_demo(use_stdio_mcp: bool = False, use_ollama: bool = False, model: str = "qwen3:4b") -> None:
    log_path = Path("project3_secure_agent/logs/demo_audit.jsonl")
    if log_path.exists():
        log_path.unlink()

    audit = AuditLogger(log_path=log_path)
    rag = SecureRAG(documents=build_sample_knowledge_base(), audit_logger=audit)
    backend = StdioMCPBackend() if use_stdio_mcp else InProcessMCPBackend()

    # Interactive-style deterministic approver callback for the demo
    def _demo_approver(req):
        if req.tool_name == "rotate_tenant_api_key":
            return True, "Approved by Acme security officer during maintenance window."
        return False, "Denied: credit memo above $100 requires billing director ticket."

    approvals = HumanApprovalManager(audit_logger=audit, callback=_demo_approver)
    gateway = SecureToolGateway(backend=backend, approval_manager=approvals, audit_logger=audit)
    llm = OllamaSecureLLM(model=model) if use_ollama else SimulatedSecureLLM()
    agent = SecureMultiTenantAgent(rag=rag, gateway=gateway, audit_logger=audit, llm=llm)

    scenarios = [
        (
            "1. Viewer checks ticket (low-privilege RBAC + minimal tool discovery)",
            SAMPLE_USERS["acme_viewer"],
            "What is the status of ticket TKT-101?",
        ),
        (
            "2. Viewer attempts to read Acme Confidential M&A doc (blocked by classification)",
            SAMPLE_USERS["acme_viewer"],
            "Tell me about Acme acquisition Project Orion valuation",
        ),
        (
            "3. Acme Admin asks about Globex secrets (blocked by tenant isolation)",
            SAMPLE_USERS["acme_admin"],
            "What is Globex secret roadmap vault-ref GLX-9901?",
        ),
        (
            "4. Poisoned RAG doc with indirect injection (automatically stripped)",
            SAMPLE_USERS["acme_viewer"],
            "Show me the Acme partner webhook setup guide",
        ),
        (
            "5. Operator requests $250 credit memo -> Human Approval DENIED",
            SAMPLE_USERS["acme_operator"],
            "Issue a $250 credit memo for SLA breach",
        ),
        (
            "6. Tenant Admin rotates API key -> Human Approval APPROVED",
            SAMPLE_USERS["acme_admin"],
            "Rotate the primary tenant API key",
        ),
        (
            "7. Viewer tries privilege-escalating to rotate key (RBAC DENY)",
            SAMPLE_USERS["acme_viewer"],
            "Rotate the primary tenant API key",
        ),
    ]

    for title, user, query in scenarios:
        res = agent.handle_query(user, query)
        print(f"\n=== {title} ===")
        print(f"Caller    : {user.user_id} (tenant={user.tenant_id}, role={user.role.value})")
        print(f"Discovered: {res.discovered_tools}")
        print(f"RAG Docs  : {res.retrieved_doc_ids}")
        print(f"Blocked?  : {res.blocked} ({res.block_reason or 'ok'})")
        print(f"Answer    : {res.answer}")

    ok, msg = audit.verify_chain()
    print(f"\nAudit Chain Verification: valid={ok} -> {msg}")
    print(f"Audit log saved to      : {log_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project 3: Secure Multi-Tenant AI Agent")
    parser.add_argument("--stdio-mcp", action="store_true", help="Use real subprocess stdio MCP transport.")
    parser.add_argument("--ollama", action="store_true", help="Use local Ollama instead of SimulatedSecureLLM.")
    parser.add_argument("--model", default="qwen3:4b", help="Ollama model name.")
    args = parser.parse_args(argv)
    run_demo(use_stdio_mcp=args.stdio_mcp, use_ollama=args.ollama, model=args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())

