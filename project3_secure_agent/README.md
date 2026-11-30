# Project 3 — Secure Multi-Tenant AI Agent

A defense-in-depth multi-tenant AI agent implementing role-based access control, tenant-isolated RAG, dynamic MCP tool discovery, permission-gated tool execution, human approval workflows, tamper-evident SHA-256 audit logging, and automated security testing.

## Architecture & Security Controls

- **Multiple User Roles** (`auth.py`, `models.py`): `VIEWER`, `ANALYST`, `OPERATOR`, `TENANT_ADMIN` with distinct document clearances (`public`, `internal`, `confidential`) and tool permissions.
- **Tenant-Level Document Isolation & Secure RAG** (`rag.py`):
  - Physical/logical partition by `tenant_id` plus pre-retrieval role-classification filtering.
  - Post-retrieval invariant check raising `PermissionError` on any cross-tenant mismatch.
  - Indirect prompt-injection scanner stripping poisoned documents before reaching the LLM.
- **MCP Integration** (`mcp_server.py`, `mcp_client.py`):
  - Real `mcp 2.x` `MCPServer` exposing 5 tenant-scoped tools with RBAC & risk metadata, connectable over real `stdio` JSON-RPC (`StdioMCPBackend`) or in-process (`InProcessMCPBackend`).
- **Dynamic Tool Discovery & Permission-Based Execution** (`tool_gateway.py`):
  - Queries MCP `list_tools()` dynamically and exposes only tools matching `user.role` to the LLM.
  - Re-validates RBAC permissions and blocks cross-tenant parameter spoofing (`tenant_id="globex"`) before calling MCP.
- **Human Approval (HITL)** (`approval.py`):
  - Pauses or requests supervisor sign-off for high-risk tools (`rotate_tenant_api_key`) and dollar-thresholded actions (`issue_credit_memo > $100`), rejecting cross-tenant or under-privileged approvers.
- **Tamper-Evident Audit Logs** (`audit.py`):
  - Appends SHA-256 hash-chained JSONL records (`seq`, `prev_hash`, `entry_hash`) verifiable via `verify_chain()`.

## Quick Start

Run all tests (Projects 1 + 2 + 3 security & stdio MCP tests):
```bash
.venv/bin/pytest
```

Run the 7-scenario multi-tenant security demo:
```bash
.venv/bin/python -m project3_secure_agent.cli
```

Run the demo over live subprocess `stdio` MCP transport:
```bash
.venv/bin/python -m project3_secure_agent.cli --stdio-mcp
```

