"""FastAPI application factory and ASGI entry point for AxiomDev."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis

from app.api.platform.router import platform_router
from app.api.v1.health import router as root_health_router
from app.api.v1.router import v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.metrics import AxiomMetrics, metrics_router
from app.core.middleware import (
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.database.session import DatabaseManager
from app.modules.gpu.monitor import GpuMonitor
from app.modules.providers.registry import ProviderRegistry
from app.modules.providers.schemas import ProviderConfig
from app.modules.quotas.service import RedisRateLimiter
from app.modules.scheduling.scheduler import LocalAsyncScheduler

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup initialization and graceful shutdown hooks."""
    settings: Settings = app.state.settings
    logger.info(
        "Starting AxiomDev application",
        extra={
            "app_name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
        },
    )
    gpu_monitor: GpuMonitor = app.state.gpu_monitor
    if settings.gpu_monitor_enabled and settings.app_env != "test":
        await gpu_monitor.start()

    shutdown_callbacks = getattr(app.state, "shutdown_callbacks", [])
    try:
        yield
    finally:
        logger.info("Shutting down AxiomDev application")
        await gpu_monitor.stop()
        for callback in reversed(shutdown_callbacks):
            try:
                await callback()
            except Exception:
                logger.exception("Error during shutdown callback")


def create_app(
    settings: Settings | None = None,
    *,
    redis_client: Any | None = None,
    provider_registry: ProviderRegistry | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance for AxiomDev."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.app_log_level)

    app = FastAPI(
        title=f"{resolved_settings.app_name} AI Inference Platform",
        version=resolved_settings.app_version,
        description=(
            "Self-hosted developer-facing AI inference platform providing OpenAI-compatible "
            "APIs, multi-tenant RBAC, model registry, scheduling, rate limiting, usage tracking, "
            "GPU monitoring, and billing-ready infrastructure."
        ),
        debug=resolved_settings.app_debug,
        lifespan=lifespan,
        docs_url="/docs" if not resolved_settings.is_production else None,
        redoc_url="/redoc" if not resolved_settings.is_production else None,
    )
    app.state.settings = resolved_settings
    app.state.started_at = time.time()

    db_manager = DatabaseManager(resolved_settings)
    app.state.db = db_manager

    resolved_redis = redis_client
    owns_redis = False
    if resolved_redis is None and resolved_settings.app_env != "test":
        resolved_redis = Redis.from_url(resolved_settings.redis_url, decode_responses=True)
        owns_redis = True
    app.state.redis = resolved_redis

    rate_limiter = RedisRateLimiter(
        resolved_redis, fail_closed=resolved_settings.rate_limit_fail_closed
    )
    app.state.rate_limiter = rate_limiter

    registry = provider_registry or ProviderRegistry()
    if provider_registry is None and resolved_settings.ollama_base_url:
        registry.register_from_config(
            ProviderConfig(
                name="ollama-default",
                provider_type="ollama",
                base_url=resolved_settings.ollama_base_url,
                connect_timeout_seconds=resolved_settings.ollama_connect_timeout_seconds,
                request_timeout_seconds=resolved_settings.ollama_request_timeout_seconds,
                max_retries=resolved_settings.provider_max_retries,
                allow_private_urls=resolved_settings.allow_private_provider_urls,
            )
        )
    if provider_registry is None and resolved_settings.vllm_base_url:
        registry.register_from_config(
            ProviderConfig(
                name="vllm-default",
                provider_type="vllm",
                base_url=resolved_settings.vllm_base_url,
                api_key=resolved_settings.vllm_api_key or None,
                max_retries=resolved_settings.provider_max_retries,
                allow_private_urls=resolved_settings.allow_private_provider_urls,
            )
        )
    app.state.provider_registry = registry

    app.state.scheduler = LocalAsyncScheduler(
        max_concurrent_per_model=resolved_settings.scheduler_max_concurrent_per_model,
        max_concurrent_per_gpu=resolved_settings.scheduler_max_concurrent_per_gpu,
        max_queue_size=resolved_settings.scheduler_max_queue_size,
        queue_timeout_seconds=resolved_settings.scheduler_queue_timeout_seconds,
    )
    app.state.gpu_monitor = GpuMonitor(
        enabled=resolved_settings.gpu_monitor_enabled,
        poll_interval_seconds=resolved_settings.gpu_poll_interval_seconds,
        command_timeout_seconds=resolved_settings.gpu_command_timeout_seconds,
    )
    app.state.metrics = AxiomMetrics()

    app.state.readiness_probes = {"database": db_manager.health_check}
    if resolved_redis is not None:
        app.state.readiness_probes["redis"] = rate_limiter.ping

    shutdown_callbacks = [registry.close_all, db_manager.dispose]
    if owns_redis and resolved_redis is not None:
        shutdown_callbacks.append(resolved_redis.aclose)
    app.state.shutdown_callbacks = shutdown_callbacks

    # Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.app_cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Request-ID",
            "X-Organization-ID",
        ],
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
        ],
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_body_bytes=resolved_settings.max_request_body_bytes,
    )
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)

    # Routes
    app.include_router(root_health_router)
    if resolved_settings.metrics_enabled:
        app.include_router(metrics_router)
    app.include_router(v1_router)
    app.include_router(platform_router)

    return app


app = create_app()
