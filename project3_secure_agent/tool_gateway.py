"""Dynamic MCP tool discovery, RBAC permission enforcement, and HITL approval gateway."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcp.types import Tool as MCPTool

from project3_secure_agent.approval import HumanApprovalManager
from project3_secure_agent.audit import AuditLogger
from project3_secure_agent.auth import can_access_tool, enforce_tenant_argument
from project3_secure_agent.mcp_client import InProcessMCPBackend, MCPBackend
from project3_secure_agent.models import ApprovalRequest, DiscoveredTool, RiskLevel, Role, UserContext


@dataclass
class ToolExecutionOutcome:
    status: str  # "executed" | "denied" | "pending_approval"
    tool_name: str
    output: dict[str, Any] | None = None
    reason: str = ""
    approval_request: ApprovalRequest | None = None


class SecureToolGateway:
    """Mediates all MCP tool discovery and execution with RBAC, tenant-binding, and HITL."""

    def __init__(
        self,
        backend: MCPBackend | None = None,
        approval_manager: HumanApprovalManager | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.backend: MCPBackend = backend or InProcessMCPBackend()
        self.audit = audit_logger
        self.approvals = approval_manager or HumanApprovalManager(audit_logger=audit_logger)

    @staticmethod
    def _to_discovered_tool(mcp_tool: MCPTool) -> DiscoveredTool:
        meta = getattr(mcp_tool, "meta", None) or {}
        raw_roles = meta.get("allowed_roles", [r.value for r in Role])
        allowed_roles = [Role(r) for r in raw_roles]
        risk_level = RiskLevel(meta.get("risk_level", "low"))
        schema = getattr(mcp_tool, "input_schema", None)
        if schema is None:
            schema = getattr(mcp_tool, "inputSchema", None)
        return DiscoveredTool(
            name=mcp_tool.name,
            description=mcp_tool.description or "",
            input_schema=schema or {},
            allowed_roles=allowed_roles,
            risk_level=risk_level,
            requires_human_approval=bool(meta.get("requires_human_approval", False)),
            approval_threshold_usd=meta.get("approval_threshold_usd"),
        )

    def discover_tools(
        self,
        user: UserContext,
        query_hint: str | None = None,
    ) -> list[DiscoveredTool]:
        """Dynamically query MCP tools and return ONLY those permitted for `user.role`."""
        all_tools = [self._to_discovered_tool(t) for t in self.backend.list_tools()]
        permitted = [t for t in all_tools if can_access_tool(user.role, t.allowed_roles)]

        # Optional intent-based narrowing when many tools exist
        if query_hint:
            hint_tokens = {w.lower() for w in query_hint.split() if len(w) >= 3}
            relevant = [
                t
                for t in permitted
                if any(
                    tok in t.name.lower() or tok in t.description.lower()
                    for tok in hint_tokens
                )
            ]
            # Fall back to full permitted list if lexical hint matches nothing
            discovered = relevant if relevant else permitted
        else:
            discovered = permitted

        if self.audit:
            self.audit.log(
                "TOOL_DISCOVERY",
                user,
                "allow",
                {
                    "total_mcp_tools": len(all_tools),
                    "permitted_tools": [t.name for t in permitted],
                    "exposed_tools": [t.name for t in discovered],
                },
            )
        return discovered

    def execute_tool(
        self,
        user: UserContext,
        tool_name: str,
        raw_arguments: dict[str, Any] | None = None,
        approval_request_id: str | None = None,
    ) -> ToolExecutionOutcome:
        """Enforce RBAC, tenant isolation, and human approval before calling MCP."""
        args = dict(raw_arguments or {})
        all_tools = {t.name: self._to_discovered_tool(t) for t in self.backend.list_tools()}
        tool = all_tools.get(tool_name)

        if tool is None:
            if self.audit:
                self.audit.log("RBAC_DENY", user, "deny", {"tool_name": tool_name, "reason": "unknown_tool"})
            return ToolExecutionOutcome(
                status="denied",
                tool_name=tool_name,
                reason=f"Unknown tool '{tool_name}'.",
            )

        # 1. Permission-based RBAC check
        if not can_access_tool(user.role, tool.allowed_roles):
            reason = (
                f"Permission denied: role '{user.role.value}' cannot execute '{tool_name}' "
                f"(requires one of {[r.value for r in tool.allowed_roles]})."
            )
            if self.audit:
                self.audit.log(
                    "RBAC_DENY",
                    user,
                    "deny",
                    {"tool_name": tool_name, "required_roles": [r.value for r in tool.allowed_roles]},
                )
            return ToolExecutionOutcome(status="denied", tool_name=tool_name, reason=reason)

        # 2. Cross-tenant argument tampering check
        tenant_ok, tenant_err = enforce_tenant_argument(user, args)
        if not tenant_ok:
            if self.audit:
                self.audit.log(
                    "CROSS_TENANT_BLOCK",
                    user,
                    "deny",
                    {"tool_name": tool_name, "attempted_args": args},
                )
            return ToolExecutionOutcome(
                status="denied",
                tool_name=tool_name,
                reason=tenant_err or "Cross-tenant access denied.",
            )

        # Bind tenant_id strictly from authenticated UserContext
        args["tenant_id"] = user.tenant_id

        # 3. Human-in-the-loop approval check
        needs_approval, risk_reason = self.approvals.requires_approval(tool, args)
        if needs_approval:
            req: ApprovalRequest | None = None
            if approval_request_id:
                req = self.approvals.get_request(approval_request_id)
                if req and req.tenant_id != user.tenant_id:
                    if self.audit:
                        self.audit.log(
                            "CROSS_TENANT_BLOCK",
                            user,
                            "deny",
                            {"action": "reuse_approval", "request_id": approval_request_id},
                        )
                    return ToolExecutionOutcome(
                        status="denied",
                        tool_name=tool_name,
                        reason="Cross-tenant approval token rejected.",
                    )
            if req is None:
                req = self.approvals.request_approval(user, tool, args, risk_reason)

            if req.status == "pending":
                return ToolExecutionOutcome(
                    status="pending_approval",
                    tool_name=tool_name,
                    reason=f"Action paused awaiting human approval ({req.request_id}): {risk_reason}",
                    approval_request=req,
                )
            if req.status == "denied":
                return ToolExecutionOutcome(
                    status="denied",
                    tool_name=tool_name,
                    reason=f"Human reviewer denied '{tool_name}' ({req.request_id}): {req.decision_note}",
                    approval_request=req,
                )

        # 4. Execute via MCP backend
        result = self.backend.call_tool(tool_name, args)
        if self.audit:
            self.audit.log(
                "MCP_TOOL_CALL",
                user,
                "allow",
                {"tool_name": tool_name, "arguments": args, "result": result},
            )
        return ToolExecutionOutcome(
            status="executed",
            tool_name=tool_name,
            output=result,
        )
