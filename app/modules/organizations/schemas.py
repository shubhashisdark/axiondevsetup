"""Pydantic schemas for organizations, memberships, invitations, and projects."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.database.models.org import OrgRole


class CreateOrganizationRequest(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    slug: str | None = Field(default=None, min_length=2, max_length=120, pattern=r"^[a-z0-9-]+$")


class UpdateOrganizationRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=200)


class OrganizationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    slug: str
    owner_id: UUID
    is_active: bool
    created_at: datetime


class MemberResponse(BaseModel):
    id: UUID
    organization_id: UUID
    user_id: UUID
    email: str
    full_name: str
    role: str
    created_at: datetime


class UpdateMemberRoleRequest(BaseModel):
    role: OrgRole


class CreateInvitationRequest(BaseModel):
    email: EmailStr
    role: OrgRole = OrgRole.DEVELOPER
    expires_in_hours: int = Field(default=72, ge=1, le=720)


class InvitationResponse(BaseModel):
    id: UUID
    organization_id: UUID
    email: str
    role: str
    expires_at: datetime
    accepted_at: datetime | None
    invitation_token: str | None = None


class AcceptInvitationRequest(BaseModel):
    token: str = Field(min_length=16, max_length=256)


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    slug: str | None = Field(default=None, min_length=2, max_length=120, pattern=r"^[a-z0-9-]+$")
    description: str = Field(default="", max_length=1000)


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    organization_id: UUID
    name: str
    slug: str
    description: str
    is_active: bool
    created_at: datetime
