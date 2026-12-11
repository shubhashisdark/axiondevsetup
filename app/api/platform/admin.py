"""Superadmin control plane endpoints (/api/v1/admin/*)."""

from __future__ import annotations

import platform
import time
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psutil
from fastapi import APIRouter, Depends, Request, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.auth_deps import get_current_superadmin
from app.core.config import Settings
from app.core.dependencies import get_app_settings
from app.database.models.auth import User
from app.database.models.model_registry import RegisteredModel
from app.database.session import get_db_session
from app.modules.gpu.monitor import GpuMonitor
from app.modules.models.schemas import (
    CreateModelAliasRequest,
    CreateModelRequest,
    CreateProviderRequest,
    ProviderAdminResponse,
    RegisteredModelResponse,
    UpdateModelRequest,
)
from app.modules.models.service import ModelRegistryService
from app.modules.providers.registry import ProviderRegistry
from app.modules.quotas.service import RedisRateLimiter
from app.modules.scheduling.scheduler import LocalAsyncScheduler

router = APIRouter(
    prefix="/admin",
    tags=["Admin"],
    dependencies=[Depends(get_current_superadmin)],
)


def _to_model_response(m: RegisteredModel) -> RegisteredModelResponse:
    loaded_aliases = m.__dict__.get("aliases") or []
    return RegisteredModelResponse(
        id=m.id,
        model_id=m.model_id,
        display_name=m.display_name,
        provider_id=m.provider_id,
        provider_model_id=m.provider_model_id,
        version=m.version,
        capabilities_json=m.capabilities_json,
        context_window=m.context_window,
        max_output_tokens=m.max_output_tokens,
        status=m.status,
        visibility=m.visibility,
        organization_id=m.organization_id,
        deployment_id=m.deployment_id,
        is_active=m.is_active,
        last_health_check_at=m.last_health_check_at,
        created_at=m.created_at,
        aliases=[a.alias for a in loaded_aliases],
    )


@router.get("/gpu")
async def get_gpu_status(request: Request) -> dict[str, Any]:
    """Return latest non-blocking cached GPU telemetry snapshot."""
    monitor: GpuMonitor = request.app.state.gpu_monitor
    return monitor.get_snapshot().to_dict()


@router.get("/system")
async def get_system_status(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Return system resource utilization, DB/Redis status, and uptime."""
    db_ok, db_detail = await request.app.state.db.health_check()
    limiter: RedisRateLimiter = request.app.state.rate_limiter
    redis_ok, redis_detail = await limiter.ping()

    vm = psutil.virtual_memory()
    started_at: float = getattr(request.app.state, "started_at", time.time())
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "timestamp": datetime.now(UTC).isoformat(),
        "uptime_seconds": round(max(0.0, time.time() - started_at), 2),
        "host": {
            "os": platform.system(),
            "release": platform.release(),
            "python_version": platform.python_version(),
            "cpu_count": psutil.cpu_count(logical=True),
            "memory_total_mb": int(vm.total // (1024 * 1024)),
            "memory_used_pct": vm.percent,
        },
        "dependencies": {
            "database": {"healthy": db_ok, "detail": db_detail},
            "redis": {"healthy": redis_ok, "detail": redis_detail},
        },
    }


@router.get("/runtime-status")
async def get_runtime_status(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """Return scheduler capacity, provider health, GPU snapshot, and model counts."""
    scheduler: LocalAsyncScheduler = request.app.state.scheduler
    providers: ProviderRegistry = request.app.state.provider_registry
    gpu_monitor: GpuMonitor = request.app.state.gpu_monitor

    total_models = (await session.execute(select(func.count(RegisteredModel.id)))).scalar_one()
    ready_models = (
        await session.execute(
            select(func.count(RegisteredModel.id)).where(
                RegisteredModel.is_active.is_(True), RegisteredModel.status == "ready"
            )
        )
    ).scalar_one()

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "scheduler": scheduler.stats_dict(),
        "providers": await providers.health_all(),
        "gpu": gpu_monitor.get_snapshot().to_dict(),
        "models": {"total": int(total_models), "ready": int(ready_models)},
    }


@router.post(
    "/providers",
    response_model=ProviderAdminResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_provider(
    body: CreateProviderRequest,
    request: Request,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ProviderAdminResponse:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    provider = await svc.register_provider(
        name=body.name,
        provider_type=body.provider_type.value,
        base_url=body.base_url,
        api_key=body.api_key,
        is_enabled=body.is_enabled,
        connect_timeout_seconds=body.connect_timeout_seconds,
        request_timeout_seconds=body.request_timeout_seconds,
        max_retries=body.max_retries,
        config_json=body.config_json,
        actor_user_id=admin.id,
    )
    return ProviderAdminResponse.model_validate(provider)


@router.get("/providers", response_model=list[ProviderAdminResponse])
async def list_providers(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> list[ProviderAdminResponse]:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    providers = await svc.list_providers()
    return [ProviderAdminResponse.model_validate(p) for p in providers]


@router.post("/providers/{provider_id}/discover", response_model=list[RegisteredModelResponse])
async def discover_provider_models(
    provider_id: UUID,
    request: Request,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> list[RegisteredModelResponse]:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    models = await svc.discover_provider_models(provider_id, actor_user_id=admin.id)
    return [_to_model_response(m) for m in models]


@router.post(
    "/models",
    response_model=RegisteredModelResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_model(
    body: CreateModelRequest,
    request: Request,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> RegisteredModelResponse:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    model = await svc.register_model(
        model_id=body.model_id,
        display_name=body.display_name,
        provider_id=body.provider_id,
        provider_model_id=body.provider_model_id,
        version=body.version,
        capabilities=body.capabilities,
        context_window=body.context_window,
        max_output_tokens=body.max_output_tokens,
        status=body.status.value,
        visibility=body.visibility.value,
        organization_id=body.organization_id,
        deployment_id=body.deployment_id,
        runtime_config=body.runtime_config,
        hardware_requirements=body.hardware_requirements,
        pricing_metadata=body.pricing_metadata,
        is_active=body.is_active,
        actor_user_id=admin.id,
    )
    return _to_model_response(model)


@router.get("/models", response_model=list[RegisteredModelResponse])
async def list_all_models(
    session: AsyncSession = Depends(get_db_session),
) -> list[RegisteredModelResponse]:
    stmt = (
        select(RegisteredModel)
        .options(selectinload(RegisteredModel.aliases))
        .order_by(RegisteredModel.model_id.asc())
    )
    models = list((await session.execute(stmt)).scalars().all())
    return [_to_model_response(m) for m in models]


@router.patch("/models/{model_pk}", response_model=RegisteredModelResponse)
async def update_model(
    model_pk: UUID,
    body: UpdateModelRequest,
    request: Request,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> RegisteredModelResponse:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    model = await svc.update_model(
        model_pk,
        updates=body.model_dump(exclude_unset=True),
        actor_user_id=admin.id,
    )
    return _to_model_response(model)


@router.post("/models/{model_pk}/aliases", status_code=status.HTTP_201_CREATED)
async def add_model_alias(
    model_pk: UUID,
    body: CreateModelAliasRequest,
    request: Request,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, str]:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    rec = await svc.create_alias(
        model_pk=model_pk,
        alias=body.alias,
        organization_id=body.organization_id,
        actor_user_id=admin.id,
    )
    return {"id": str(rec.id), "alias": rec.alias, "model_pk": str(rec.model_pk)}


@router.post("/models/{model_pk}/health")
async def trigger_model_health(
    model_pk: UUID,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> dict[str, Any]:
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    return await svc.check_model_health(model_pk)
