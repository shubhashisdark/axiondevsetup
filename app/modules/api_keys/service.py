"""API key lifecycle service with HMAC-SHA256 hashing and immediate revocation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    NotFoundError,
    ValidationError,
)
from app.core.security import generate_api_key, hash_api_key, verify_api_key_hash
from app.database.models.auth import ApiKey, ApiKeyPermission, User
from app.database.models.org import Organization, Project
from app.database.models.usage import UsageRecord
from app.modules.audit.service import AuditService
from app.modules.organizations.rbac import OrgPermission, has_org_permission
from app.modules.organizations.service import OrganizationService

VALID_API_KEY_SCOPES = frozenset(
    {
        "inference:chat",
        "inference:completions",
        "inference:embeddings",
        "models:read",
        "usage:read",
        "*",
    }
)


@dataclass(frozen=True, slots=True)
class AuthenticatedApiKey:
    """Verified API key principal resolved from database hash lookup."""

    api_key_id: UUID
    user_id: UUID
    email: str
    organization_id: UUID
    project_id: UUID | None
    scopes: frozenset[str]
    rate_limit_rpm: int | None
    monthly_token_quota: int | None


class ApiKeyService:
    """Create, list, revoke, and authenticate hashed API keys."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.orgs = OrganizationService(session)
        self.audit = AuditService(session)

    async def _resolve_org_id(self, user: User, organization_id: UUID | None) -> UUID:
        if organization_id is not None:
            return organization_id
        orgs = await self.orgs.list_user_organizations(user)
        if not orgs:
            raise ValidationError("User does not belong to any organization.")
        return orgs[0].id

    async def create_key(
        self,
        *,
        user: User,
        name: str,
        organization_id: UUID | None = None,
        project_id: UUID | None = None,
        scopes: list[str] | None = None,
        expires_in_days: int | None = None,
        rate_limit_rpm: int | None = None,
        monthly_token_quota: int | None = None,
        environment: str = "live",
    ) -> tuple[ApiKey, str, list[str]]:
        org_id = await self._resolve_org_id(user, organization_id)
        await self.orgs.authorize(
            organization_id=org_id, user=user, permission=OrgPermission.API_KEY_WRITE
        )

        if project_id is not None:
            project = (
                await self.session.execute(
                    select(Project).where(
                        Project.id == project_id, Project.organization_id == org_id
                    )
                )
            ).scalar_one_or_none()
            if project is None:
                raise NotFoundError("Project not found in the target organization.")

        resolved_scopes = list(dict.fromkeys(scopes or ["inference:chat", "models:read"]))
        invalid = [s for s in resolved_scopes if s not in VALID_API_KEY_SCOPES]
        if invalid:
            raise ValidationError(f"Invalid API key scopes: {', '.join(invalid)}.", param="scopes")

        prefix = (
            self.settings.api_key_prefix_test
            if environment == "test"
            else self.settings.api_key_prefix_live
        )
        generated = generate_api_key(pepper=self.settings.api_key_pepper, prefix=prefix)
        expires_at = (
            datetime.now(UTC) + timedelta(days=expires_in_days)
            if expires_in_days is not None
            else None
        )

        api_key = ApiKey(
            user_id=user.id,
            organization_id=org_id,
            project_id=project_id,
            name=name.strip(),
            key_prefix=generated.key_prefix,
            key_hash=generated.key_hash,
            is_active=True,
            expires_at=expires_at,
            rate_limit_rpm=rate_limit_rpm,
            monthly_token_quota=monthly_token_quota,
        )
        self.session.add(api_key)
        await self.session.flush()

        for scope in resolved_scopes:
            self.session.add(ApiKeyPermission(api_key_id=api_key.id, scope=scope, resource_id="*"))
        await self.session.flush()

        await self.audit.record(
            action="api_key.created",
            resource_type="api_key",
            resource_id=str(api_key.id),
            organization_id=org_id,
            actor_user_id=user.id,
            metadata={"key_prefix": api_key.key_prefix, "scopes": resolved_scopes},
        )
        return api_key, generated.raw_key, resolved_scopes

    async def list_keys(self, *, user: User, organization_id: UUID | None = None) -> list[ApiKey]:
        org_id = await self._resolve_org_id(user, organization_id)
        membership = await self.orgs.authorize(
            organization_id=org_id, user=user, permission=OrgPermission.API_KEY_READ
        )
        stmt = (
            select(ApiKey)
            .options(selectinload(ApiKey.permissions))
            .where(ApiKey.organization_id == org_id)
            .order_by(ApiKey.created_at.desc())
        )
        # Non-admin members only see their own keys
        if membership is not None and not has_org_permission(
            membership.role, OrgPermission.API_KEY_REVOKE_ANY
        ):
            stmt = stmt.where(ApiKey.user_id == user.id)
        return list((await self.session.execute(stmt)).scalars().all())

    async def revoke_key(self, *, user: User, key_id: UUID) -> ApiKey:
        api_key = (
            await self.session.execute(
                select(ApiKey).options(selectinload(ApiKey.permissions)).where(ApiKey.id == key_id)
            )
        ).scalar_one_or_none()
        if api_key is None:
            raise NotFoundError("API key not found.")

        membership = await self.orgs.get_membership(api_key.organization_id, user.id)
        if membership is None and not user.is_superadmin:
            # Never disclose existence of another organization's key
            raise NotFoundError("API key not found.")

        is_owner_of_key = api_key.user_id == user.id
        can_revoke_any = user.is_superadmin or (
            membership is not None
            and has_org_permission(membership.role, OrgPermission.API_KEY_REVOKE_ANY)
        )
        if not (is_owner_of_key or can_revoke_any):
            raise AuthorizationError("You do not have permission to revoke this API key.")

        api_key.is_active = False
        api_key.revoked_at = datetime.now(UTC)
        await self.session.flush()

        await self.audit.record(
            action="api_key.revoked",
            resource_type="api_key",
            resource_id=str(api_key.id),
            organization_id=api_key.organization_id,
            actor_user_id=user.id,
            metadata={"key_prefix": api_key.key_prefix},
        )
        return api_key

    async def get_usage_stats(
        self, *, user: User, key_id: UUID
    ) -> dict[str, int | UUID | datetime | None]:
        api_key = await self.session.get(ApiKey, key_id)
        if api_key is None:
            raise NotFoundError("API key not found.")
        membership = await self.orgs.get_membership(api_key.organization_id, user.id)
        if membership is None and not user.is_superadmin:
            raise NotFoundError("API key not found.")
        if (
            api_key.user_id != user.id
            and not user.is_superadmin
            and (
                membership is None
                or not has_org_permission(membership.role, OrgPermission.API_KEY_REVOKE_ANY)
            )
        ):
            raise AuthorizationError("Insufficient permissions to view this API key's usage.")

        stmt = select(
            func.count(UsageRecord.id),
            func.coalesce(func.sum(UsageRecord.input_tokens), 0),
            func.coalesce(func.sum(UsageRecord.output_tokens), 0),
            func.coalesce(func.sum(UsageRecord.total_tokens), 0),
            func.coalesce(func.sum(UsageRecord.cost_micro_usd), 0),
        ).where(
            UsageRecord.api_key_id == api_key.id,
            UsageRecord.organization_id == api_key.organization_id,
        )
        row = (await self.session.execute(stmt)).one()
        return {
            "api_key_id": api_key.id,
            "organization_id": api_key.organization_id,
            "total_requests": int(row[0]),
            "total_input_tokens": int(row[1]),
            "total_output_tokens": int(row[2]),
            "total_tokens": int(row[3]),
            "total_cost_micro_usd": int(row[4]),
            "last_used_at": api_key.last_used_at,
        }

    async def authenticate_raw_key(self, raw_key: str) -> AuthenticatedApiKey:
        """Verify a raw API key via HMAC-SHA256 hash lookup and constant-time check."""
        cleaned = raw_key.strip()
        if not cleaned:
            raise AuthenticationError("Missing API key.", code="missing_api_key")

        computed_hash = hash_api_key(cleaned, self.settings.api_key_pepper)
        stmt = (
            select(ApiKey, User, Organization)
            .options(selectinload(ApiKey.permissions))
            .join(User, User.id == ApiKey.user_id)
            .join(Organization, Organization.id == ApiKey.organization_id)
            .where(ApiKey.key_hash == computed_hash)
        )
        row = (await self.session.execute(stmt)).first()
        if row is None:
            raise AuthenticationError("Invalid API key.", code="invalid_api_key")

        api_key, user, org = row
        if not verify_api_key_hash(cleaned, api_key.key_hash, self.settings.api_key_pepper):
            raise AuthenticationError("Invalid API key.", code="invalid_api_key")
        if not api_key.is_active or api_key.revoked_at is not None:
            raise AuthenticationError("API key has been revoked.", code="revoked_api_key")
        if api_key.expires_at is not None:
            exp = api_key.expires_at
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=UTC)
            if exp < datetime.now(UTC):
                raise AuthenticationError("API key has expired.", code="expired_api_key")
        if not user.is_active:
            raise AuthenticationError("User account is disabled.", code="account_disabled")
        if not org.is_active:
            raise AuthenticationError("Organization is disabled.", code="organization_disabled")

        api_key.last_used_at = datetime.now(UTC)
        await self.session.flush()

        scopes = frozenset(p.scope for p in api_key.permissions)
        return AuthenticatedApiKey(
            api_key_id=api_key.id,
            user_id=user.id,
            email=user.email,
            organization_id=org.id,
            project_id=api_key.project_id,
            scopes=scopes,
            rate_limit_rpm=api_key.rate_limit_rpm,
            monthly_token_quota=api_key.monthly_token_quota,
        )
