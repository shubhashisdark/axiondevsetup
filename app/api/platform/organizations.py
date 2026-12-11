"""Organization, member, invitation, and project management endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import get_current_user
from app.database.models.auth import User
from app.database.session import get_db_session
from app.modules.organizations.schemas import (
    AcceptInvitationRequest,
    CreateInvitationRequest,
    CreateOrganizationRequest,
    CreateProjectRequest,
    InvitationResponse,
    MemberResponse,
    OrganizationResponse,
    ProjectResponse,
    UpdateMemberRoleRequest,
    UpdateOrganizationRequest,
)
from app.modules.organizations.service import OrganizationService

router = APIRouter(tags=["Organizations & Projects"])


@router.post(
    "/organizations",
    response_model=OrganizationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_organization(
    body: CreateOrganizationRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> OrganizationResponse:
    org = await OrganizationService(session).create_organization(
        owner=current_user, name=body.name, slug=body.slug
    )
    return OrganizationResponse.model_validate(org)


@router.get("/organizations", response_model=list[OrganizationResponse])
async def list_organizations(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[OrganizationResponse]:
    orgs = await OrganizationService(session).list_user_organizations(current_user)
    return [OrganizationResponse.model_validate(o) for o in orgs]


@router.get("/organizations/{org_id}", response_model=OrganizationResponse)
async def get_organization(
    org_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> OrganizationResponse:
    org = await OrganizationService(session).get_organization(org_id, current_user)
    return OrganizationResponse.model_validate(org)


@router.patch("/organizations/{org_id}", response_model=OrganizationResponse)
async def update_organization(
    org_id: UUID,
    body: UpdateOrganizationRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> OrganizationResponse:
    org = await OrganizationService(session).update_organization(
        org_id, current_user, name=body.name
    )
    return OrganizationResponse.model_validate(org)


@router.get("/organizations/{org_id}/members", response_model=list[MemberResponse])
async def list_members(
    org_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[MemberResponse]:
    rows = await OrganizationService(session).list_members(org_id, current_user)
    return [
        MemberResponse(
            id=member.id,
            organization_id=member.organization_id,
            user_id=member.user_id,
            email=user.email,
            full_name=user.full_name,
            role=member.role,
            created_at=member.created_at,
        )
        for member, user in rows
    ]


@router.patch("/organizations/{org_id}/members/{user_id}", response_model=dict)
async def update_member_role(
    org_id: UUID,
    user_id: UUID,
    body: UpdateMemberRoleRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    member = await OrganizationService(session).update_member_role(
        organization_id=org_id,
        actor=current_user,
        target_user_id=user_id,
        new_role=body.role,
    )
    return {"id": str(member.id), "role": member.role}


@router.delete(
    "/organizations/{org_id}/members/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def remove_member(
    org_id: UUID,
    user_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> Response:
    await OrganizationService(session).remove_member(
        organization_id=org_id, actor=current_user, target_user_id=user_id
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/organizations/{org_id}/invitations",
    response_model=InvitationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_invitation(
    org_id: UUID,
    body: CreateInvitationRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> InvitationResponse:
    inv, raw_token = await OrganizationService(session).create_invitation(
        organization_id=org_id,
        actor=current_user,
        email=body.email,
        role=body.role,
        expires_in_hours=body.expires_in_hours,
    )
    return InvitationResponse(
        id=inv.id,
        organization_id=inv.organization_id,
        email=inv.email,
        role=inv.role,
        expires_at=inv.expires_at,
        accepted_at=inv.accepted_at,
        invitation_token=raw_token,
    )


@router.post("/invitations/accept", response_model=dict)
async def accept_invitation(
    body: AcceptInvitationRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    member = await OrganizationService(session).accept_invitation(
        raw_token=body.token, user=current_user
    )
    return {
        "organization_id": str(member.organization_id),
        "user_id": str(member.user_id),
        "role": member.role,
    }


@router.post(
    "/organizations/{org_id}/projects",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_project(
    org_id: UUID,
    body: CreateProjectRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ProjectResponse:
    project = await OrganizationService(session).create_project(
        organization_id=org_id,
        actor=current_user,
        name=body.name,
        slug=body.slug,
        description=body.description,
    )
    return ProjectResponse.model_validate(project)


@router.get("/organizations/{org_id}/projects", response_model=list[ProjectResponse])
async def list_projects(
    org_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[ProjectResponse]:
    projects = await OrganizationService(session).list_projects(
        organization_id=org_id, user=current_user
    )
    return [ProjectResponse.model_validate(p) for p in projects]
