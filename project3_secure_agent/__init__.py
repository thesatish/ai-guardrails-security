"""Project 3: Secure Multi-Tenant AI Agent."""

from project3_secure_agent.agent import OllamaSecureLLM, SecureMultiTenantAgent, SimulatedSecureLLM
from project3_secure_agent.approval import HumanApprovalManager
from project3_secure_agent.audit import AuditLogger
from project3_secure_agent.auth import SAMPLE_USERS, allowed_classifications, can_access_tool
from project3_secure_agent.mcp_client import InProcessMCPBackend, StdioMCPBackend
from project3_secure_agent.models import (
    ApprovalRequest,
    AuditEntry,
    DiscoveredTool,
    DocClassification,
    RetrievedChunk,
    RiskLevel,
    Role,
    SecureAgentResponse,
    TenantDocument,
    UserContext,
)
from project3_secure_agent.rag import SecureRAG, build_sample_knowledge_base
from project3_secure_agent.tool_gateway import SecureToolGateway, ToolExecutionOutcome

__all__ = [
    "ApprovalRequest",
    "AuditEntry",
    "AuditLogger",
    "DiscoveredTool",
    "DocClassification",
    "HumanApprovalManager",
    "InProcessMCPBackend",
    "OllamaSecureLLM",
    "RetrievedChunk",
    "RiskLevel",
    "Role",
    "SAMPLE_USERS",
    "SecureAgentResponse",
    "SecureMultiTenantAgent",
    "SecureRAG",
    "SecureToolGateway",
    "SimulatedSecureLLM",
    "StdioMCPBackend",
    "TenantDocument",
    "ToolExecutionOutcome",
    "UserContext",
    "allowed_classifications",
    "build_sample_knowledge_base",
    "can_access_tool",
]

