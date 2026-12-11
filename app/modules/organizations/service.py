"""Organization, membership, invitation, and project service with strict tenant isolation."""

from __future__ import annotations

import hashlib
import re
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    AuthorizationError,
    ConflictError,
    NotFoundError,
    ValidationError,
)
from app.database.models.auth import User
from app.database.models.org import (
    Organization,
    OrganizationInvitation,
    OrganizationMember,
    OrgRole,
    Project,
)
from app.modules.audit.service import AuditService
from app.modules.organizations.rbac import OrgPermission, require_org_permission

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    base = _SLUG_RE.sub("-", value.lower()).strip("-")
    return base[:100] or f"org-{secrets.token_hex(4)}"


class OrganizationService:
    """Business logic for multi-tenant organizations, projects, and RBAC."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.audit = AuditService(session)

    async def get_membership(
        self, organization_id: UUID, user_id: UUID
    ) -> OrganizationMember | None:
        stmt = select(OrganizationMember).where(
            OrganizationMember.organization_id == organization_id,
            OrganizationMember.user_id == user_id,
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def authorize(
        self,
        *,
        organization_id: UUID,
        user: User,
        permission: OrgPermission,
    ) -> OrganizationMember | None:
        """Enforce tenant membership and RBAC permission at the service layer."""
        membership = await self.get_membership(organization_id, user.id)
        if membership is None:
            if user.is_superadmin:
                return None
            raise AuthorizationError("You do not have access to this organization.")
        require_org_permission(membership.role, permission)
        return membership

    async def create_organization(
        self,
        *,
        owner: User,
        name: str,
        slug: str | None = None,
    ) -> Organization:
        resolved_slug = slug or slugify(name)
        existing = (
            await self.session.execute(
                select(Organization).where(Organization.slug == resolved_slug)
            )
        ).scalar_one_or_none()
        if existing is not None:
            if slug is not None:
                raise ConflictError(f"Organization slug '{resolved_slug}' already exists.")
            resolved_slug = f"{resolved_slug[:90]}-{secrets.token_hex(3)}"

        org = Organization(name=name.strip(), slug=resolved_slug, owner_id=owner.id)
        self.session.add(org)
        await self.session.flush()

        member = OrganizationMember(
            organization_id=org.id,
            user_id=owner.id,
            role=OrgRole.OWNER.value,
        )
        default_project = Project(
            organization_id=org.id,
            name="Default Project",
            slug="default",
            description="Default workspace project",
        )
        self.session.add_all([member, default_project])
        await self.session.flush()

        await self.audit.record(
            action="organization.created",
            resource_type="organization",
            resource_id=str(org.id),
            organization_id=org.id,
            actor_user_id=owner.id,
            metadata={"slug": org.slug},
        )
        return org

    async def list_user_organizations(self, user: User) -> list[Organization]:
        stmt = (
            select(Organization)
            .join(OrganizationMember, OrganizationMember.organization_id == Organization.id)
            .where(OrganizationMember.user_id == user.id, Organization.is_active.is_(True))
            .order_by(Organization.created_at.asc())
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_organization(self, organization_id: UUID, user: User) -> Organization:
        await self.authorize(
            organization_id=organization_id, user=user, permission=OrgPermission.ORG_READ
        )
        org = await self.session.get(Organization, organization_id)
        if org is None:
            raise NotFoundError("Organization not found.")
        return org

    async def update_organization(
        self, organization_id: UUID, user: User, *, name: str | None
    ) -> Organization:
        await self.authorize(
            organization_id=organization_id, user=user, permission=OrgPermission.ORG_UPDATE
        )
        org = await self.session.get(Organization, organization_id)
        if org is None:
            raise NotFoundError("Organization not found.")
        if name is not None:
            org.name = name.strip()
        await self.session.flush()
        await self.audit.record(
            action="organization.updated",
            resource_type="organization",
            resource_id=str(org.id),
            organization_id=org.id,
            actor_user_id=user.id,
        )
        return org

    async def list_members(
        self, organization_id: UUID, user: User
    ) -> list[tuple[OrganizationMember, User]]:
        await self.authorize(
            organization_id=organization_id, user=user, permission=OrgPermission.MEMBER_READ
        )
        stmt = (
            select(OrganizationMember, User)
            .join(User, User.id == OrganizationMember.user_id)
            .where(OrganizationMember.organization_id == organization_id)
            .order_by(OrganizationMember.created_at.asc())
        )
        return list((await self.session.execute(stmt)).all())

    async def update_member_role(
        self,
        *,
        organization_id: UUID,
        actor: User,
        target_user_id: UUID,
        new_role: OrgRole,
    ) -> OrganizationMember:
        actor_membership = await self.authorize(
            organization_id=organization_id, user=actor, permission=OrgPermission.MEMBER_MANAGE
        )
        if new_role == OrgRole.OWNER and (
            actor_membership is not None and actor_membership.role != OrgRole.OWNER.value
        ):
            raise AuthorizationError("Only an organization owner can assign the owner role.")

        member = await self.get_membership(organization_id, target_user_id)
        if member is None:
            raise NotFoundError("Organization member not found.")

        if member.role == OrgRole.OWNER.value and new_role != OrgRole.OWNER:
            owner_count = (
                await self.session.execute(
                    select(func.count(OrganizationMember.id)).where(
                        OrganizationMember.organization_id == organization_id,
                        OrganizationMember.role == OrgRole.OWNER.value,
                    )
                )
            ).scalar_one()
            if owner_count <= 1:
                raise ValidationError("Organization must retain at least one owner.")

        member.role = new_role.value
        await self.session.flush()
        await self.audit.record(
            action="organization.member_role_updated",
            resource_type="organization_member",
            resource_id=str(member.id),
            organization_id=organization_id,
            actor_user_id=actor.id,
            metadata={"target_user_id": str(target_user_id), "new_role": new_role.value},
        )
        return member

    async def remove_member(
        self, *, organization_id: UUID, actor: User, target_user_id: UUID
    ) -> None:
        await self.authorize(
            organization_id=organization_id, user=actor, permission=OrgPermission.MEMBER_MANAGE
        )
        member = await self.get_membership(organization_id, target_user_id)
        if member is None:
            raise NotFoundError("Organization member not found.")
        if member.role == OrgRole.OWNER.value:
            owner_count = (
                await self.session.execute(
                    select(func.count(OrganizationMember.id)).where(
                        OrganizationMember.organization_id == organization_id,
                        OrganizationMember.role == OrgRole.OWNER.value,
                    )
                )
            ).scalar_one()
            if owner_count <= 1:
                raise ValidationError("Cannot remove the last owner from an organization.")
        await self.session.delete(member)
        await self.session.flush()
        await self.audit.record(
            action="organization.member_removed",
            resource_type="organization_member",
            resource_id=str(member.id),
            organization_id=organization_id,
            actor_user_id=actor.id,
            metadata={"target_user_id": str(target_user_id)},
        )

    async def create_invitation(
        self,
        *,
        organization_id: UUID,
        actor: User,
        email: str,
        role: OrgRole,
        expires_in_hours: int = 72,
    ) -> tuple[OrganizationInvitation, str]:
        actor_membership = await self.authorize(
            organization_id=organization_id, user=actor, permission=OrgPermission.INVITE_MANAGE
        )
        if role == OrgRole.OWNER and (
            actor_membership is not None and actor_membership.role != OrgRole.OWNER.value
        ):
            raise AuthorizationError("Only owners can invite another owner.")

        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        invitation = OrganizationInvitation(
            organization_id=organization_id,
            email=email.strip().lower(),
            role=role.value,
            token_hash=token_hash,
            invited_by_id=actor.id,
            expires_at=datetime.now(UTC) + timedelta(hours=expires_in_hours),
        )
        self.session.add(invitation)
        await self.session.flush()
        await self.audit.record(
            action="organization.invitation_created",
            resource_type="organization_invitation",
            resource_id=str(invitation.id),
            organization_id=organization_id,
            actor_user_id=actor.id,
            metadata={"email": invitation.email, "role": invitation.role},
        )
        return invitation, raw_token

    async def accept_invitation(self, *, raw_token: str, user: User) -> OrganizationMember:
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        invitation = (
            await self.session.execute(
                select(OrganizationInvitation).where(
                    OrganizationInvitation.token_hash == token_hash
                )
            )
        ).scalar_one_or_none()
        if invitation is None or invitation.revoked_at is not None:
            raise NotFoundError("Invitation not found or revoked.")
        if invitation.accepted_at is not None:
            raise ConflictError("Invitation has already been accepted.")
        expires_at = invitation.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at < datetime.now(UTC):
            raise ValidationError("Invitation has expired.")
        if invitation.email.lower() != user.email.lower():
            raise AuthorizationError("Invitation email does not match the authenticated user.")

        existing = await self.get_membership(invitation.organization_id, user.id)
        if existing is not None:
            invitation.accepted_at = datetime.now(UTC)
            await self.session.flush()
            return existing

        member = OrganizationMember(
            organization_id=invitation.organization_id,
            user_id=user.id,
            role=invitation.role,
            invited_by_id=invitation.invited_by_id,
        )
        invitation.accepted_at = datetime.now(UTC)
        self.session.add(member)
        await self.session.flush()
        await self.audit.record(
            action="organization.invitation_accepted",
            resource_type="organization_member",
            resource_id=str(member.id),
            organization_id=invitation.organization_id,
            actor_user_id=user.id,
        )
        return member

    async def create_project(
        self,
        *,
        organization_id: UUID,
        actor: User,
        name: str,
        slug: str | None = None,
        description: str = "",
    ) -> Project:
        await self.authorize(
            organization_id=organization_id, user=actor, permission=OrgPermission.PROJECT_WRITE
        )
        resolved_slug = slug or slugify(name)
        dup = (
            await self.session.execute(
                select(Project).where(
                    Project.organization_id == organization_id,
                    Project.slug == resolved_slug,
                )
            )
        ).scalar_one_or_none()
        if dup is not None:
            raise ConflictError(f"Project slug '{resolved_slug}' already exists in organization.")
        project = Project(
            organization_id=organization_id,
            name=name.strip(),
            slug=resolved_slug,
            description=description.strip(),
        )
        self.session.add(project)
        await self.session.flush()
        await self.audit.record(
            action="project.created",
            resource_type="project",
            resource_id=str(project.id),
            organization_id=organization_id,
            actor_user_id=actor.id,
        )
        return project

    async def list_projects(self, *, organization_id: UUID, user: User) -> list[Project]:
        await self.authorize(
            organization_id=organization_id, user=user, permission=OrgPermission.PROJECT_READ
        )
        stmt = (
            select(Project)
            .where(Project.organization_id == organization_id, Project.is_active.is_(True))
            .order_by(Project.created_at.asc())
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_project(self, *, organization_id: UUID, project_id: UUID, user: User) -> Project:
        await self.authorize(
            organization_id=organization_id, user=user, permission=OrgPermission.PROJECT_READ
        )
        stmt = select(Project).where(
            Project.id == project_id,
            Project.organization_id == organization_id,
        )
        project = (await self.session.execute(stmt)).scalar_one_or_none()
        if project is None:
            raise NotFoundError("Project not found in organization.")
        return project
