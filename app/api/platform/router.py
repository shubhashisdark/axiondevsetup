"""Top-level platform API router mounted at /api/v1."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.platform.admin import router as admin_router
from app.api.platform.auth import router as auth_router
from app.api.platform.billing import router as billing_router
from app.api.platform.keys import router as keys_router
from app.api.platform.organizations import router as organizations_router
from app.api.platform.usage import router as usage_router
from app.api.platform.users import router as users_router

platform_router = APIRouter(prefix="/api/v1")
platform_router.include_router(auth_router)
platform_router.include_router(users_router)
platform_router.include_router(keys_router)
platform_router.include_router(organizations_router)
platform_router.include_router(usage_router)
platform_router.include_router(billing_router)
platform_router.include_router(admin_router)
