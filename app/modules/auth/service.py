"""Authentication service: Argon2id registration, login, JWT/refresh rotation, verification."""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import AuthenticationError, ConflictError, ValidationError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_jwt_token,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from app.database.models.auth import RefreshToken, User
from app.database.models.org import Organization
from app.modules.audit.service import AuditService
from app.modules.organizations.service import OrganizationService


class AuthService:
    """User registration, authentication, token lifecycle, and email verification."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.orgs = OrganizationService(session)
        self.audit = AuditService(session)

    async def register(
        self,
        *,
        email: str,
        password: str,
        full_name: str = "",
        organization_name: str | None = None,
        is_superadmin: bool = False,
        ip_address: str | None = None,
    ) -> tuple[User, Organization, str]:
        normalized_email = email.strip().lower()
        existing = (
            await self.session.execute(select(User).where(User.email == normalized_email))
        ).scalar_one_or_none()
        if existing is not None:
            raise ConflictError("An account with this email already exists.")

        verification_token = secrets.token_urlsafe(32)
        verification_hash = hashlib.sha256(verification_token.encode("utf-8")).hexdigest()

        user = User(
            email=normalized_email,
            password_hash=hash_password(password),
            full_name=full_name.strip(),
            is_active=True,
            is_verified=False,
            is_superadmin=is_superadmin,
            email_verification_token_hash=verification_hash,
        )
        self.session.add(user)
        await self.session.flush()

        org_name = (
            organization_name.strip()
            if organization_name
            else f"{full_name.strip() or normalized_email.split('@')[0]}'s Workspace"
        )
        default_org = await self.orgs.create_organization(owner=user, name=org_name)

        await self.audit.record(
            action="auth.registered",
            resource_type="user",
            resource_id=str(user.id),
            organization_id=default_org.id,
            actor_user_id=user.id,
            ip_address=ip_address,
        )
        return user, default_org, verification_token

    async def issue_tokens(
        self,
        *,
        user: User,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[str, str, int]:
        access_token = create_access_token(
            subject=str(user.id),
            secret_key=self.settings.jwt_secret_key,
            algorithm=self.settings.jwt_algorithm,
            expires_minutes=self.settings.jwt_access_token_expire_minutes,
            extra_claims={"email": user.email, "is_superadmin": user.is_superadmin},
        )
        refresh_token, jti, expires_at = create_refresh_token(
            subject=str(user.id),
            secret_key=self.settings.jwt_secret_key,
            algorithm=self.settings.jwt_algorithm,
            expires_days=self.settings.jwt_refresh_token_expire_days,
        )
        refresh_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()
        record = RefreshToken(
            user_id=user.id,
            jti=jti,
            token_hash=refresh_hash,
            expires_at=expires_at,
            user_agent=user_agent[:512] if user_agent else None,
            ip_address=ip_address,
        )
        self.session.add(record)
        await self.session.flush()
        return access_token, refresh_token, self.settings.jwt_access_token_expire_minutes * 60

    async def login(
        self,
        *,
        email: str,
        password: str,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[User, str, str, int, UUID | None]:
        normalized_email = email.strip().lower()
        user = (
            await self.session.execute(select(User).where(User.email == normalized_email))
        ).scalar_one_or_none()

        if user is None or not verify_password(password, user.password_hash):
            raise AuthenticationError("Invalid email or password.", code="invalid_credentials")
        if not user.is_active:
            raise AuthenticationError("User account is disabled.", code="account_disabled")

        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)
        user.last_login_at = datetime.now(UTC)
        await self.session.flush()

        access_token, refresh_token, expires_in = await self.issue_tokens(
            user=user, user_agent=user_agent, ip_address=ip_address
        )
        orgs = await self.orgs.list_user_organizations(user)
        default_org_id = orgs[0].id if orgs else None

        await self.audit.record(
            action="auth.login",
            resource_type="user",
            resource_id=str(user.id),
            organization_id=default_org_id,
            actor_user_id=user.id,
            ip_address=ip_address,
        )
        return user, access_token, refresh_token, expires_in, default_org_id

    async def refresh(
        self,
        *,
        refresh_token: str,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[User, str, str, int]:
        payload = decode_jwt_token(
            token=refresh_token,
            secret_key=self.settings.jwt_secret_key,
            algorithm=self.settings.jwt_algorithm,
            expected_type="refresh",
        )
        token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()
        stored = (
            await self.session.execute(
                select(RefreshToken).where(
                    RefreshToken.jti == payload["jti"],
                    RefreshToken.token_hash == token_hash,
                )
            )
        ).scalar_one_or_none()
        if stored is None or stored.revoked_at is not None:
            raise AuthenticationError("Refresh token is invalid or revoked.", code="token_revoked")
        expires_at = stored.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at < datetime.now(UTC):
            raise AuthenticationError("Refresh token has expired.", code="token_expired")

        user = await self.session.get(User, stored.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("User account is disabled.", code="account_disabled")

        stored.revoked_at = datetime.now(UTC)
        await self.session.flush()

        access, new_refresh, expires_in = await self.issue_tokens(
            user=user, user_agent=user_agent, ip_address=ip_address
        )
        return user, access, new_refresh, expires_in

    async def logout(self, *, refresh_token: str, actor_user_id: UUID | None = None) -> None:
        token_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()
        stored = (
            await self.session.execute(
                select(RefreshToken).where(RefreshToken.token_hash == token_hash)
            )
        ).scalar_one_or_none()
        if stored is not None and stored.revoked_at is None:
            stored.revoked_at = datetime.now(UTC)
            await self.session.flush()
            await self.audit.record(
                action="auth.logout",
                resource_type="refresh_token",
                resource_id=str(stored.id),
                actor_user_id=actor_user_id or stored.user_id,
            )

    async def verify_email(self, *, raw_token: str) -> User:
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        user = (
            await self.session.execute(
                select(User).where(User.email_verification_token_hash == token_hash)
            )
        ).scalar_one_or_none()
        if user is None:
            raise ValidationError("Invalid or already used email verification token.")
        user.is_verified = True
        user.email_verified_at = datetime.now(UTC)
        user.email_verification_token_hash = None
        await self.session.flush()
        await self.audit.record(
            action="auth.email_verified",
            resource_type="user",
            resource_id=str(user.id),
            actor_user_id=user.id,
        )
        return user
