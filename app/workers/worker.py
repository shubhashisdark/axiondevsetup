"""ARQ worker entrypoint: `arq app.workers.worker.WorkerSettings`."""

from __future__ import annotations

import logging
from typing import Any

from arq import cron
from arq.connections import RedisSettings

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.database.session import DatabaseManager
from app.modules.providers.registry import ProviderRegistry
from app.workers.tasks import (
    aggregate_usage_window,
    cleanup_expired_api_keys,
    execute_model_operation,
    generate_org_billing_invoice,
    monitor_model_health,
    prune_audit_logs,
    sync_provider_models,
)

logger = logging.getLogger(__name__)


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.app_log_level)
    ctx["settings"] = settings
    ctx["db"] = DatabaseManager(settings)
    ctx["provider_registry"] = ProviderRegistry()
    logger.info("AxiomDev ARQ worker started")


async def shutdown(ctx: dict[str, Any]) -> None:
    logger.info("AxiomDev ARQ worker shutting down")
    providers: ProviderRegistry | None = ctx.get("provider_registry")
    if providers is not None:
        await providers.close_all()
    db: DatabaseManager | None = ctx.get("db")
    if db is not None:
        await db.dispose()


class WorkerSettings:
    """ARQ worker configuration with cron schedules and bounded retries."""

    functions = [
        cleanup_expired_api_keys,
        aggregate_usage_window,
        generate_org_billing_invoice,
        monitor_model_health,
        sync_provider_models,
        prune_audit_logs,
        execute_model_operation,
    ]
    cron_jobs = [
        cron(cleanup_expired_api_keys, minute=0),  # hourly
        cron(monitor_model_health, minute={0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55}),
        cron(sync_provider_models, minute=15),  # hourly
        cron(aggregate_usage_window, hour=0, minute=5),  # daily
        cron(prune_audit_logs, hour=2, minute=0),  # daily retention
    ]
    on_startup = startup
    on_shutdown = shutdown
    max_tries = 3
    retry_jobs = True
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
