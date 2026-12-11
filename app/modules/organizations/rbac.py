"""Service-layer Role-Based Access Control (RBAC) definitions."""

from __future__ import annotations

from enum import StrEnum

from app.core.exceptions import AuthorizationError
from app.database.models.org import OrgRole


class OrgPermission(StrEnum):
    ORG_READ = "org:read"
    ORG_UPDATE = "org:update"
    ORG_DELETE = "org:delete"
    MEMBER_READ = "member:read"
    MEMBER_MANAGE = "member:manage"
    INVITE_MANAGE = "invite:manage"
    PROJECT_READ = "project:read"
    PROJECT_WRITE = "project:write"
    API_KEY_READ = "api_key:read"
    API_KEY_WRITE = "api_key:write"
    API_KEY_REVOKE_ANY = "api_key:revoke_any"
    USAGE_READ = "usage:read"
    BILLING_READ = "billing:read"
    BILLING_MANAGE = "billing:manage"
    MODEL_READ = "model:read"
    MODEL_MANAGE = "model:manage"


ROLE_PERMISSIONS: dict[OrgRole, frozenset[OrgPermission]] = {
    OrgRole.VIEWER: frozenset(
        {
            OrgPermission.ORG_READ,
            OrgPermission.MEMBER_READ,
            OrgPermission.PROJECT_READ,
            OrgPermission.USAGE_READ,
            OrgPermission.MODEL_READ,
        }
    ),
    OrgRole.DEVELOPER: frozenset(
        {
            OrgPermission.ORG_READ,
            OrgPermission.MEMBER_READ,
            OrgPermission.PROJECT_READ,
            OrgPermission.PROJECT_WRITE,
            OrgPermission.API_KEY_READ,
            OrgPermission.API_KEY_WRITE,
            OrgPermission.USAGE_READ,
            OrgPermission.MODEL_READ,
        }
    ),
    OrgRole.ADMIN: frozenset(
        {
            OrgPermission.ORG_READ,
            OrgPermission.ORG_UPDATE,
            OrgPermission.MEMBER_READ,
            OrgPermission.MEMBER_MANAGE,
            OrgPermission.INVITE_MANAGE,
            OrgPermission.PROJECT_READ,
            OrgPermission.PROJECT_WRITE,
            OrgPermission.API_KEY_READ,
            OrgPermission.API_KEY_WRITE,
            OrgPermission.API_KEY_REVOKE_ANY,
            OrgPermission.USAGE_READ,
            OrgPermission.BILLING_READ,
            OrgPermission.BILLING_MANAGE,
            OrgPermission.MODEL_READ,
            OrgPermission.MODEL_MANAGE,
        }
    ),
    OrgRole.OWNER: frozenset(OrgPermission),
}


def has_org_permission(role: str | OrgRole, permission: OrgPermission) -> bool:
    """Return True if the role grants the requested organization permission."""
    try:
        resolved = OrgRole(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS[resolved]


def require_org_permission(role: str | OrgRole | None, permission: OrgPermission) -> None:
    """Raise AuthorizationError if role is missing or lacks the required permission."""
    if role is None or not has_org_permission(role, permission):
        raise AuthorizationError(
            f"Insufficient permissions: '{permission.value}' is required for this organization."
        )
