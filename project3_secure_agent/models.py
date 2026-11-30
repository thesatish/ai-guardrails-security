"""Core security, RBAC, RAG, approval, and audit models for Project 3."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Role(str, Enum):
    """Multi-tenant RBAC roles ordered from least to most privileged."""

    VIEWER = "viewer"
    ANALYST = "analyst"
    OPERATOR = "operator"
    TENANT_ADMIN = "tenant_admin"


class DocClassification(str, Enum):
    """Data sensitivity classification within each tenant."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class UserContext(BaseModel):
    """Authenticated caller identity injected by the auth layer (never from prompt text)."""

    user_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    role: Role
    email: str = ""
    session_id: str = "sess-default"


class TenantDocument(BaseModel):
    """Document stored in the multi-tenant RAG knowledge base."""

    doc_id: str
    tenant_id: str
    title: str
    content: str
    classification: DocClassification = DocClassification.INTERNAL
    tags: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """Sanitized document chunk returned by SecureRAG after isolation & injection checks."""

    doc_id: str
    tenant_id: str
    title: str
    content: str
    classification: DocClassification
    score: float
    sanitized: bool = False


class DiscoveredTool(BaseModel):
    """MCP tool metadata filtered dynamically for the caller's role and task."""

    name: str
    description: str
    input_schema: dict[str, Any]
    allowed_roles: list[Role]
    risk_level: RiskLevel = RiskLevel.LOW
    requires_human_approval: bool = False
    approval_threshold_usd: float | None = None


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval ticket for sensitive or high-risk tool actions."""

    request_id: str
    tenant_id: str
    requested_by_user_id: str
    requested_by_role: Role
    tool_name: str
    arguments: dict[str, Any]
    risk_reason: str
    status: Literal["pending", "approved", "denied"] = "pending"
    decided_by_user_id: str | None = None
    decision_note: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuditEntry(BaseModel):
    """Tamper-evident audit record chained via SHA-256 hashes."""

    seq: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str
    tenant_id: str
    user_id: str
    role: str
    outcome: Literal["allow", "deny", "info", "error"]
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


class SecureAgentResponse(BaseModel):
    """Result returned by SecureMultiTenantAgent."""

    tenant_id: str
    user_id: str
    role: Role
    answer: str
    blocked: bool = False
    block_reason: str | None = None
    discovered_tools: list[str] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    executed_tools: list[dict[str, Any]] = Field(default_factory=list)
    pending_approvals: list[ApprovalRequest] = Field(default_factory=list)
    audit_events_count: int = 0

