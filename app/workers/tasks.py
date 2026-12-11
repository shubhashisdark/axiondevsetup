"""Idempotent background job handlers executed by ARQ workers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select

from app.core.config import Settings
from app.database.models.auth import ApiKey
from app.database.models.model_registry import ModelProvider, RegisteredModel
from app.database.models.operations import AuditLog, EventSeverity, SystemEvent
from app.database.models.usage import UsageRecord
from app.database.session import DatabaseManager
from app.modules.billing.service import BillingService
from app.modules.models.service import ModelRegistryService
from app.modules.providers.registry import ProviderRegistry

logger = logging.getLogger(__name__)


async def cleanup_expired_api_keys(ctx: dict[str, Any]) -> dict[str, int]:
    """Deactivate expired API keys idempotently."""
    db: DatabaseManager = ctx["db"]
    now = datetime.now(UTC)
    deactivated = 0
    async for session in db.session():
        stmt = select(ApiKey).where(
            ApiKey.is_active.is_(True),
            ApiKey.expires_at.is_not(None),
            ApiKey.expires_at < now,
        )
        expired_keys = list((await session.execute(stmt)).scalars().all())
        for key in expired_keys:
            key.is_active = False
            key.revoked_at = now
            deactivated += 1
        if deactivated:
            session.add(
                SystemEvent(
                    event_type="worker.expired_keys_cleaned",
                    severity=EventSeverity.INFO.value,
                    component="worker",
                    message=f"Deactivated {deactivated} expired API keys.",
                    metadata_json={"count": deactivated},
                )
            )
    return {"deactivated_keys": deactivated}


async def aggregate_usage_window(ctx: dict[str, Any], hours: int = 24) -> dict[str, Any]:
    """Aggregate usage totals over the trailing window across organizations."""
    db: DatabaseManager = ctx["db"]
    since = datetime.now(UTC) - timedelta(hours=max(1, hours))
    summaries: list[dict[str, Any]] = []
    async for session in db.session():
        stmt = (
            select(
                UsageRecord.organization_id,
                func.count(UsageRecord.id),
                func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                func.coalesce(func.sum(UsageRecord.cost_micro_usd), 0),
            )
            .where(UsageRecord.recorded_at >= since)
            .group_by(UsageRecord.organization_id)
        )
        for org_id, reqs, tokens, cost in (await session.execute(stmt)).all():
            summaries.append(
                {
                    "organization_id": str(org_id),
                    "requests": int(reqs),
                    "total_tokens": int(tokens),
                    "cost_micro_usd": int(cost),
                }
            )
    return {"window_hours": hours, "organizations": len(summaries), "summaries": summaries}


async def generate_org_billing_invoice(
    ctx: dict[str, Any],
    organization_id: str,
    period_start_iso: str,
    period_end_iso: str,
) -> dict[str, Any]:
    """Generate a billing invoice for an organization over a closed billing period."""
    db: DatabaseManager = ctx["db"]
    async for session in db.session():
        invoice = await BillingService(session).generate_invoice_for_period(
            organization_id=UUID(organization_id),
            period_start=datetime.fromisoformat(period_start_iso),
            period_end=datetime.fromisoformat(period_end_iso),
        )
        return {
            "invoice_id": str(invoice.id),
            "invoice_number": invoice.invoice_number,
            "total_cents": int(invoice.total_cents),
        }
    return {}


async def monitor_model_health(ctx: dict[str, Any]) -> dict[str, Any]:
    """Run health checks for all active registered models and record alerts on outages."""
    db: DatabaseManager = ctx["db"]
    providers: ProviderRegistry = ctx["provider_registry"]
    settings: Settings = ctx["settings"]
    checked = 0
    unhealthy = 0

    async for session in db.session():
        models = list(
            (
                await session.execute(
                    select(RegisteredModel).where(RegisteredModel.is_active.is_(True))
                )
            )
            .scalars()
            .all()
        )
        svc = ModelRegistryService(session, providers, settings)
        for model in models:
            res = await svc.check_model_health(model.id)
            checked += 1
            if not res["healthy"]:
                unhealthy += 1
                session.add(
                    SystemEvent(
                        event_type="model.health_check_failed",
                        severity=EventSeverity.WARNING.value,
                        component="model_monitor",
                        message=f"Model '{model.model_id}' failed health check.",
                        metadata_json=res,
                    )
                )
    return {"checked": checked, "unhealthy": unhealthy}


async def sync_provider_models(ctx: dict[str, Any]) -> dict[str, Any]:
    """Discover and synchronize model metadata from enabled inference providers."""
    db: DatabaseManager = ctx["db"]
    providers: ProviderRegistry = ctx["provider_registry"]
    settings: Settings = ctx["settings"]
    synced_total = 0

    async for session in db.session():
        enabled = list(
            (await session.execute(select(ModelProvider).where(ModelProvider.is_enabled.is_(True))))
            .scalars()
            .all()
        )
        svc = ModelRegistryService(session, providers, settings)
        for prov in enabled:
            try:
                models = await svc.discover_provider_models(prov.id)
                synced_total += len(models)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed syncing provider %s: %s", prov.name, type(exc).__name__)
    return {"synced_models": synced_total}


async def prune_audit_logs(ctx: dict[str, Any], retention_days: int = 90) -> dict[str, int]:
    """Enforce audit log retention policy."""
    db: DatabaseManager = ctx["db"]
    cutoff = datetime.now(UTC) - timedelta(days=max(1, retention_days))
    async for session in db.session():
        result = await session.execute(delete(AuditLog).where(AuditLog.created_at < cutoff))
        return {"deleted_audit_logs": int(result.rowcount or 0)}
    return {"deleted_audit_logs": 0}


async def execute_model_operation(
    ctx: dict[str, Any], provider_name: str, model_name: str, operation: str
) -> dict[str, Any]:
    """Execute background load/unload model operations on a registered provider."""
    providers: ProviderRegistry = ctx["provider_registry"]
    client = providers.get(provider_name)
    if operation == "load":
        return await client.load_model(model_name)
    if operation == "unload":
        return await client.unload_model(model_name)
    raise ValueError(f"Unsupported model operation '{operation}'.")
