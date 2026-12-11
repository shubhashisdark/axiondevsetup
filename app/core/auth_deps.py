"""Authentication FastAPI dependencies separating JWT dashboard/admin auth from API keys."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from fastapi import Depends, Header
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.dependencies import get_app_settings
from app.core.exceptions import AuthenticationError, AuthorizationError
from app.core.logging import org_id_ctx, user_id_ctx
from app.core.security import decode_jwt_token
from app.database.models.auth import User
from app.database.session import get_db_session
from app.modules.api_keys.service import ApiKeyService


@dataclass(frozen=True, slots=True)
class AuthPrincipal:
    """Unified caller identity injected into inference and platform endpoints."""

    auth_type: Literal["jwt", "api_key"]
    user_id: UUID
    email: str
    is_superadmin: bool
    organization_id: UUID
    project_id: UUID | None = None
    api_key_id: UUID | None = None
    scopes: frozenset[str] = frozenset({"*"})
    rate_limit_rpm: int | None = None
    monthly_token_quota: int | None = None

    def require_scope(self, scope: str) -> None:
        if "*" in self.scopes or scope in self.scopes:
            return
        raise AuthorizationError(f"API key lacks required scope '{scope}'.")


def _extract_bearer(authorization: str | None) -> str:
    if not authorization:
        raise AuthenticationError("Missing Authorization header.", code="missing_authorization")
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AuthenticationError(
            "Authorization header must use Bearer scheme.", code="invalid_authorization_header"
        )
    return parts[1].strip()


async def get_current_user(
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> User:
    """Authenticate a dashboard/platform user via signed JWT access token."""
    token = _extract_bearer(authorization)
    if token.startswith((settings.api_key_prefix_live, settings.api_key_prefix_test)):
        raise AuthenticationError(
            "Dashboard session JWT required; customer API keys are not accepted on this endpoint.",
            code="jwt_required",
        )
    payload = decode_jwt_token(
        token=token,
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
        expected_type="access",
    )
    try:
        user_id = UUID(str(payload["sub"]))
    except ValueError as exc:
        raise AuthenticationError("Invalid token subject.", code="invalid_token") from exc

    user = await session.get(User, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User not found or inactive.", code="account_disabled")
    user_id_ctx.set(str(user.id))
    return user


async def get_current_superadmin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Require an authenticated platform superadmin JWT (customer API keys are always rejected)."""
    if not current_user.is_superadmin:
        raise AuthorizationError("Administrator privileges required.")
    return current_user


async def get_inference_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> AuthPrincipal:
    """Authenticate an OpenAI-compatible inference request using an AxiomDev API key."""
    raw_key = x_api_key.strip() if x_api_key else _extract_bearer(authorization)
    service = ApiKeyService(session, settings)
    key_principal = await service.authenticate_raw_key(raw_key)

    user_id_ctx.set(str(key_principal.user_id))
    org_id_ctx.set(str(key_principal.organization_id))
    return AuthPrincipal(
        auth_type="api_key",
        user_id=key_principal.user_id,
        email=key_principal.email,
        is_superadmin=False,
        organization_id=key_principal.organization_id,
        project_id=key_principal.project_id,
        api_key_id=key_principal.api_key_id,
        scopes=key_principal.scopes,
        rate_limit_rpm=key_principal.rate_limit_rpm,
        monthly_token_quota=key_principal.monthly_token_quota,
    )
