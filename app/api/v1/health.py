"""Liveness and readiness health check endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.core.config import Settings
from app.core.dependencies import get_app_settings

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    timestamp: str


class ReadinessResponse(BaseModel):
    status: str
    checks: dict[str, dict[str, Any]]
    timestamp: str


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return service liveness state without blocking on downstream I/O."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(UTC).isoformat(),
    )


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def readiness_check(request: Request) -> JSONResponse:
    """Evaluate registered readiness probes (DB, Redis, providers) when configured."""
    checks: dict[str, dict[str, Any]] = {}
    readiness_probes: dict[str, Any] = getattr(request.app.state, "readiness_probes", {})

    all_ok = True
    for name, probe in readiness_probes.items():
        try:
            ok, detail = await probe()
            checks[name] = {"status": "ok" if ok else "unhealthy", "detail": detail}
            if not ok:
                all_ok = False
        except Exception as exc:  # noqa: BLE001
            checks[name] = {"status": "unhealthy", "detail": type(exc).__name__}
            all_ok = False

    payload = ReadinessResponse(
        status="ready" if all_ok else "degraded",
        checks=checks,
        timestamp=datetime.now(UTC).isoformat(),
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )
