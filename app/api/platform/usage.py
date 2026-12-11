"""Tenant-scoped usage analytics and request history endpoints (/api/v1/usage*)."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import get_current_user
from app.core.exceptions import ValidationError
from app.database.models.auth import User
from app.database.session import get_db_session
from app.modules.organizations.rbac import OrgPermission
from app.modules.organizations.service import OrganizationService
from app.modules.usage.schemas import (
    RequestLogResponse,
    UsageRecordResponse,
    UsageSummaryResponse,
)
from app.modules.usage.service import UsageService

router = APIRouter(prefix="/usage", tags=["Usage & Analytics"])


async def _resolve_authorized_org(
    session: AsyncSession, user: User, organization_id: UUID | None
) -> UUID:
    org_svc = OrganizationService(session)
    if organization_id is None:
        orgs = await org_svc.list_user_organizations(user)
        if not orgs:
            raise ValidationError("User does not belong to any organization.")
        organization_id = orgs[0].id
    await org_svc.authorize(
        organization_id=organization_id, user=user, permission=OrgPermission.USAGE_READ
    )
    return organization_id


@router.get("", response_model=list[UsageRecordResponse])
async def list_usage(
    organization_id: UUID | None = Query(default=None),
    model_id: str | None = Query(default=None),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[UsageRecordResponse]:
    org_id = await _resolve_authorized_org(session, current_user, organization_id)
    records = await UsageService(session).list_usage(
        organization_id=org_id,
        model_id=model_id,
        since=since,
        until=until,
        limit=limit,
        offset=offset,
    )
    return [UsageRecordResponse.model_validate(r) for r in records]


@router.get("/summary", response_model=UsageSummaryResponse)
async def get_usage_summary(
    organization_id: UUID | None = Query(default=None),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> UsageSummaryResponse:
    org_id = await _resolve_authorized_org(session, current_user, organization_id)
    return await UsageService(session).get_summary(organization_id=org_id, since=since, until=until)


@router.get("/requests", response_model=list[RequestLogResponse])
async def list_inference_requests(
    organization_id: UUID | None = Query(default=None),
    model_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[RequestLogResponse]:
    org_id = await _resolve_authorized_org(session, current_user, organization_id)
    rows = await UsageService(session).list_requests(
        organization_id=org_id, model_id=model_id, limit=limit, offset=offset
    )
    return [RequestLogResponse.model_validate(r) for r in rows]
