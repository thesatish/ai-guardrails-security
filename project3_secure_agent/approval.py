"""Human-in-the-loop (HITL) approval workflow for sensitive/high-risk tool calls."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from project3_secure_agent.audit import AuditLogger
from project3_secure_agent.models import ApprovalRequest, DiscoveredTool, Role, UserContext

ApproverCallback = Callable[[ApprovalRequest], tuple[bool, str]]


class HumanApprovalManager:
    """Manages approval requests, tenant-scoped reviewer decisions, and pending queues."""

    APPROVER_ROLES = {Role.OPERATOR, Role.TENANT_ADMIN}

    def __init__(
        self,
        audit_logger: AuditLogger | None = None,
        callback: ApproverCallback | None = None,
    ) -> None:
        self.audit = audit_logger
        self.callback = callback
        self._requests: dict[str, ApprovalRequest] = {}

    def requires_approval(self, tool: DiscoveredTool, arguments: dict[str, Any]) -> tuple[bool, str]:
        """Determine whether a tool invocation needs explicit human sign-off."""
        if tool.requires_human_approval:
            return True, f"Tool '{tool.name}' (risk={tool.risk_level.value}) always requires human approval."
        if tool.approval_threshold_usd is not None:
            raw_amt = arguments.get("amount_usd", 0)
            try:
                amt = float(raw_amt)
            except (TypeError, ValueError):
                amt = 0.0
            if amt > tool.approval_threshold_usd:
                return (
                    True,
                    f"Amount ${amt:.2f} exceeds auto-approval threshold (${tool.approval_threshold_usd:.2f}).",
                )
        return False, ""

    def request_approval(
        self,
        user: UserContext,
        tool: DiscoveredTool,
        arguments: dict[str, Any],
        risk_reason: str,
    ) -> ApprovalRequest:
        """Create an ApprovalRequest and optionally resolve via callback."""
        req = ApprovalRequest(
            request_id=f"apr-{uuid.uuid4().hex[:8]}",
            tenant_id=user.tenant_id,
            requested_by_user_id=user.user_id,
            requested_by_role=user.role,
            tool_name=tool.name,
            arguments=dict(arguments),
            risk_reason=risk_reason,
        )
        self._requests[req.request_id] = req

        if self.audit:
            self.audit.log(
                "APPROVAL_REQUESTED",
                user,
                "info",
                {
                    "request_id": req.request_id,
                    "tool_name": tool.name,
                    "arguments": arguments,
                    "risk_reason": risk_reason,
                },
            )

        if self.callback is not None:
            approved, note = self.callback(req)
            # Callback represents an authenticated same-tenant human supervisor
            supervisor = UserContext(
                user_id="human-supervisor",
                tenant_id=user.tenant_id,
                role=Role.TENANT_ADMIN,
            )
            req = self.decide(req.request_id, approver=supervisor, approved=approved, note=note)

        return req

    def decide(
        self,
        request_id: str,
        approver: UserContext,
        approved: bool,
        note: str = "",
    ) -> ApprovalRequest:
        """Record a human reviewer's decision, enforcing same-tenant & approver-role rules."""
        req = self._requests.get(request_id)
        if req is None:
            raise KeyError(f"Unknown approval request '{request_id}'.")

        if approver.tenant_id != req.tenant_id:
            if self.audit:
                self.audit.log(
                    "CROSS_TENANT_BLOCK",
                    approver,
                    "deny",
                    {"action": "approve_request", "request_id": request_id, "target_tenant": req.tenant_id},
                )
            raise PermissionError(
                f"Cross-tenant approval denied: '{approver.tenant_id}' cannot approve '{req.tenant_id}'."
            )

        if approver.role not in self.APPROVER_ROLES:
            if self.audit:
                self.audit.log(
                    "RBAC_DENY",
                    approver,
                    "deny",
                    {"action": "approve_request", "request_id": request_id},
                )
            raise PermissionError(
                f"Role '{approver.role.value}' is not authorized to approve tool requests."
            )

        updated = req.model_copy(
            update={
                "status": "approved" if approved else "denied",
                "decided_by_user_id": approver.user_id,
                "decision_note": note,
            }
        )
        self._requests[request_id] = updated

        if self.audit:
            self.audit.log(
                "APPROVAL_DECISION",
                approver,
                "allow" if approved else "deny",
                {
                    "request_id": request_id,
                    "tool_name": req.tool_name,
                    "status": updated.status,
                    "note": note,
                },
            )
        return updated

    def get_request(self, request_id: str) -> ApprovalRequest | None:
        return self._requests.get(request_id)

