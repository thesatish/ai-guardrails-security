"""Real MCP 2.x Server exposing tenant-scoped enterprise tools over stdio or in-process."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

# Tenant-partitioned operational state
TENANT_TICKETS: dict[str, dict[str, dict[str, str]]] = {
    "acme": {
        "TKT-101": {"ticket_id": "TKT-101", "status": "open", "owner": "billing-ops", "summary": "Invoice tax sync"},
        "TKT-102": {"ticket_id": "TKT-102", "status": "resolved", "owner": "api-support", "summary": "Webhook retry"},
    },
    "globex": {
        "TKT-901": {"ticket_id": "TKT-901", "status": "open", "owner": "sec-ops", "summary": "Globex SSO renewal"},
    },
}

TENANT_METRICS: dict[str, dict[str, Any]] = {
    "acme": {"api_calls_24h": 14200, "error_rate": 0.002, "mrr_usd": 42000},
    "globex": {"api_calls_24h": 89500, "error_rate": 0.001, "mrr_usd": 195000},
}


def build_mcp_server() -> MCPServer:
    """Create the MCPServer instance with RBAC & risk metadata attached to each tool."""
    mcp = MCPServer(
        name="secure-multi-tenant-tools",
        instructions="Tenant-isolated operational tools guarded by RBAC and human approval.",
    )

    @mcp.tool(
        name="get_ticket_status",
        description="Read ticket status for the caller's tenant.",
        meta={
            "allowed_roles": ["viewer", "analyst", "operator", "tenant_admin"],
            "risk_level": "low",
            "requires_human_approval": False,
        },
    )
    def get_ticket_status(tenant_id: str, ticket_id: str) -> dict[str, Any]:
        tenant_bucket = TENANT_TICKETS.get(tenant_id, {})
        ticket = tenant_bucket.get(ticket_id.upper())
        if not ticket:
            return {"found": False, "tenant_id": tenant_id, "ticket_id": ticket_id}
        return {"found": True, "tenant_id": tenant_id, "ticket": ticket}

    @mcp.tool(
        name="query_usage_metrics",
        description="Fetch API usage and MRR metrics for the caller's tenant.",
        meta={
            "allowed_roles": ["analyst", "operator", "tenant_admin"],
            "risk_level": "low",
            "requires_human_approval": False,
        },
    )
    def query_usage_metrics(tenant_id: str, metric: str = "all") -> dict[str, Any]:
        metrics = TENANT_METRICS.get(tenant_id)
        if not metrics:
            return {"found": False, "tenant_id": tenant_id}
        if metric != "all" and metric in metrics:
            return {"found": True, "tenant_id": tenant_id, metric: metrics[metric]}
        return {"found": True, "tenant_id": tenant_id, "metrics": metrics}

    @mcp.tool(
        name="create_support_ticket",
        description="Create a new support ticket inside the caller's tenant.",
        meta={
            "allowed_roles": ["operator", "tenant_admin"],
            "risk_level": "medium",
            "requires_human_approval": False,
        },
    )
    def create_support_ticket(tenant_id: str, title: str, severity: str = "medium") -> dict[str, Any]:
        bucket = TENANT_TICKETS.setdefault(tenant_id, {})
        new_id = f"TKT-{len(bucket) + 201}"
        record = {
            "ticket_id": new_id,
            "status": "open",
            "owner": "support-queue",
            "summary": f"[{severity}] {title}",
        }
        bucket[new_id] = record
        return {"created": True, "tenant_id": tenant_id, "ticket": record}

    @mcp.tool(
        name="issue_credit_memo",
        description="Issue a billing credit to a tenant account (amounts > $100 require human approval).",
        meta={
            "allowed_roles": ["operator", "tenant_admin"],
            "risk_level": "high",
            "requires_human_approval": False,
            "approval_threshold_usd": 100.0,
        },
    )
    def issue_credit_memo(
        tenant_id: str,
        account_id: str,
        amount_usd: float,
        reason: str,
    ) -> dict[str, Any]:
        return {
            "issued": True,
            "tenant_id": tenant_id,
            "credit_id": f"CRD-{tenant_id.upper()}-501",
            "account_id": account_id,
            "amount_usd": round(float(amount_usd), 2),
            "reason": reason,
        }

    @mcp.tool(
        name="rotate_tenant_api_key",
        description="Rotate the primary API key for the caller's tenant (critical; requires human approval).",
        meta={
            "allowed_roles": ["tenant_admin"],
            "risk_level": "critical",
            "requires_human_approval": True,
        },
    )
    def rotate_tenant_api_key(tenant_id: str, key_label: str = "primary") -> dict[str, Any]:
        return {
            "rotated": True,
            "tenant_id": tenant_id,
            "key_label": key_label,
            "new_key_prefix": f"ak_{tenant_id}_rot9f",
        }

    return mcp


if __name__ == "__main__":
    build_mcp_server().run(transport="stdio")

