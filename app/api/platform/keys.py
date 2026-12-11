"""API key management endpoints (/api/v1/keys/*)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import get_current_user
from app.core.config import Settings
from app.core.dependencies import get_app_settings
from app.database.models.auth import User
from app.database.session import get_db_session
from app.modules.api_keys.schemas import (
    ApiKeySummary,
    ApiKeyUsageStatsResponse,
    CreateApiKeyRequest,
    CreateApiKeyResponse,
)
from app.modules.api_keys.service import ApiKeyService

router = APIRouter(prefix="/keys", tags=["API Keys"])


@router.post("", response_model=CreateApiKeyResponse, status_code=status.HTTP_201_CREATED)
async def create_api_key(
    body: CreateApiKeyRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CreateApiKeyResponse:
    service = ApiKeyService(session, settings)
    key, raw_key, scopes = await service.create_key(
        user=current_user,
        name=body.name,
        organization_id=body.organization_id,
        project_id=body.project_id,
        scopes=body.scopes,
        expires_in_days=body.expires_in_days,
        rate_limit_rpm=body.rate_limit_rpm,
        monthly_token_quota=body.monthly_token_quota,
        environment=body.environment,
    )
    return CreateApiKeyResponse(
        id=key.id,
        name=key.name,
        key_prefix=key.key_prefix,
        organization_id=key.organization_id,
        project_id=key.project_id,
        user_id=key.user_id,
        scopes=scopes,
        is_active=key.is_active,
        expires_at=key.expires_at,
        revoked_at=key.revoked_at,
        last_used_at=key.last_used_at,
        rate_limit_rpm=key.rate_limit_rpm,
        monthly_token_quota=key.monthly_token_quota,
        created_at=key.created_at,
        api_key=raw_key,
    )


@router.get("", response_model=list[ApiKeySummary])
async def list_api_keys(
    organization_id: UUID | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> list[ApiKeySummary]:
    service = ApiKeyService(session, settings)
    keys = await service.list_keys(user=current_user, organization_id=organization_id)
    return [
        ApiKeySummary(
            id=k.id,
            name=k.name,
            key_prefix=k.key_prefix,
            organization_id=k.organization_id,
            project_id=k.project_id,
            user_id=k.user_id,
            scopes=[p.scope for p in k.permissions],
            is_active=k.is_active,
            expires_at=k.expires_at,
            revoked_at=k.revoked_at,
            last_used_at=k.last_used_at,
            rate_limit_rpm=k.rate_limit_rpm,
            monthly_token_quota=k.monthly_token_quota,
            created_at=k.created_at,
        )
        for k in keys
    ]


@router.get("/{key_id}/usage", response_model=ApiKeyUsageStatsResponse)
async def get_api_key_usage(
    key_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ApiKeyUsageStatsResponse:
    service = ApiKeyService(session, settings)
    stats = await service.get_usage_stats(user=current_user, key_id=key_id)
    return ApiKeyUsageStatsResponse(**stats)  # type: ignore[arg-type]


@router.delete("/{key_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def revoke_api_key(
    key_id: UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> Response:
    service = ApiKeyService(session, settings)
    await service.revoke_key(user=current_user, key_id=key_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
