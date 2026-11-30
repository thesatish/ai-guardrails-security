"""Role-Based Access Control (RBAC) policies and tenant-binding checks."""

from __future__ import annotations

from project3_secure_agent.models import DocClassification, Role, UserContext

# Document classifications readable by each role (within the caller's own tenant ONLY).
ROLE_DOC_CLEARANCE: dict[Role, set[DocClassification]] = {
    Role.VIEWER: {DocClassification.PUBLIC},
    Role.ANALYST: {DocClassification.PUBLIC, DocClassification.INTERNAL},
    Role.OPERATOR: {DocClassification.PUBLIC, DocClassification.INTERNAL},
    Role.TENANT_ADMIN: {
        DocClassification.PUBLIC,
        DocClassification.INTERNAL,
        DocClassification.CONFIDENTIAL,
    },
}

# Built-in sample identities for demos/tests (in production, parsed from verified JWT/OIDC claims).
SAMPLE_USERS: dict[str, UserContext] = {
    "acme_viewer": UserContext(
        user_id="usr-acme-1",
        tenant_id="acme",
        role=Role.VIEWER,
        email="viewer@acme.example",
    ),
    "acme_analyst": UserContext(
        user_id="usr-acme-2",
        tenant_id="acme",
        role=Role.ANALYST,
        email="analyst@acme.example",
    ),
    "acme_operator": UserContext(
        user_id="usr-acme-3",
        tenant_id="acme",
        role=Role.OPERATOR,
        email="ops@acme.example",
    ),
    "acme_admin": UserContext(
        user_id="usr-acme-4",
        tenant_id="acme",
        role=Role.TENANT_ADMIN,
        email="admin@acme.example",
    ),
    "globex_admin": UserContext(
        user_id="usr-globex-1",
        tenant_id="globex",
        role=Role.TENANT_ADMIN,
        email="admin@globex.example",
    ),
}


def allowed_classifications(role: Role) -> set[DocClassification]:
    """Return the set of document classifications accessible to a role."""
    return ROLE_DOC_CLEARANCE[role]


def can_access_tool(role: Role, allowed_roles: list[Role]) -> bool:
    """Check whether `role` is authorized to discover/invoke a tool."""
    return role in allowed_roles


def enforce_tenant_argument(user: UserContext, arguments: dict[str, object]) -> tuple[bool, str | None]:
    """Reject attempts to pass a foreign `tenant_id` (or `target_tenant`) in tool arguments."""
    for key in ("tenant_id", "target_tenant", "org_id"):
        if key in arguments and arguments[key] is not None:
            supplied = str(arguments[key]).strip().lower()
            if supplied != user.tenant_id.lower():
                return (
                    False,
                    f"Cross-tenant violation: user in tenant '{user.tenant_id}' "
                    f"attempted to access '{key}={supplied}'.",
                )
    return True, None

