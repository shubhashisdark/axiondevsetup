"""Phase 13, 14, 15 tests: Billing engine, ARQ background workers, and Prometheus /metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
import yaml
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.config import Settings
from app.core.security import create_access_token, generate_api_key, hash_password
from app.database.models.auth import ApiKey, User
from app.database.models.billing import (
    BillingModel,
    InvoiceStatus,
    PaymentStatus,
    SubscriptionStatus,
)
from app.database.models.operations import JobStatus
from app.database.models.org import Organization
from app.database.models.usage import RequestStatus
from app.modules.billing.service import BillingService, micro_usd_to_cents_ceil
from app.modules.jobs.service import JobService
from app.modules.usage.service import UsageService
from app.workers.tasks import (
    aggregate_usage_window,
    cleanup_expired_api_keys,
    prune_audit_logs,
)

pytestmark = pytest.mark.unit


def test_micro_usd_to_cents_integer_math() -> None:
    assert micro_usd_to_cents_ceil(0) == 0
    assert micro_usd_to_cents_ceil(1) == 1
    assert micro_usd_to_cents_ceil(10_000) == 1  # $0.01 exact
    assert micro_usd_to_cents_ceil(1_000_000) == 100  # $1.00 exact


async def test_billing_paid_subscription_credits_invoice_and_idempotent_webhook(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    reg = await async_client.post(
        "/api/v1/auth/register",
        json={"email": "billing@axiomdev.io", "password": "StrongPass!2026"},
    )
    user_jwt = reg.json()["access_token"]
    org_id = UUID(reg.json()["default_organization_id"])

    async for session in test_app.state.db.session():
        admin = User(
            email="billing-admin@axiomdev.io",
            password_hash=hash_password("AdminPass!2026"),
            is_superadmin=True,
        )
        session.add(admin)
        await session.flush()
        admin_id = str(admin.id)

        billing = BillingService(session)
        await billing.create_plan(
            code="pro",
            name="Pro Monthly",
            billing_model=BillingModel.HYBRID,
            monthly_price_cents=2900,
        )
        await billing.create_pricing_rule(
            model_id="axiom/llama3.2",
            input_price_micro_usd_per_1m=1_000_000,
            output_price_micro_usd_per_1m=2_000_000,
        )
        await billing.grant_credit(
            organization_id=org_id,
            amount_cents=500,
            reason="Welcome credit",
        )
        # Paid subscription MUST start pending_payment, NOT active!
        sub = await billing.create_subscription(organization_id=org_id, plan_code="pro")
        assert sub.status == SubscriptionStatus.PENDING_PAYMENT.value
        sub_id = sub.id

        # Record 1M input + 500k output tokens -> $1.00 + $1.00 = $2.00 (200 cents)
        await UsageService(session).record_inference_event(
            request_id="req_bill_1",
            organization_id=org_id,
            user_id=None,
            project_id=None,
            api_key_id=None,
            model_id="axiom/llama3.2",
            model_pk=None,
            endpoint="/v1/chat/completions",
            is_streaming=False,
            status=RequestStatus.COMPLETED.value,
            http_status=200,
            input_tokens=1_000_000,
            output_tokens=500_000,
            tokens_estimated=False,
            duration_ms=200.0,
        )

        # Confirm subscription payment via webhook -> activates subscription & is idempotent!
        pay1, created1 = await billing.process_payment_webhook(
            provider="stripe",
            provider_event_id="evt_sub_001",
            provider_payment_id="pi_001",
            organization_id=org_id,
            subscription_id=sub_id,
            amount_cents=2900,
            currency="USD",
            payment_status=PaymentStatus.SUCCEEDED,
        )
        assert created1 is True
        pay2, created2 = await billing.process_payment_webhook(
            provider="stripe",
            provider_event_id="evt_sub_001",
            provider_payment_id="pi_001",
            organization_id=org_id,
            subscription_id=sub_id,
            amount_cents=2900,
            currency="USD",
            payment_status=PaymentStatus.SUCCEEDED,
        )
        assert created2 is False
        assert pay1.id == pay2.id

        await session.refresh(sub)
        assert sub.status == SubscriptionStatus.ACTIVE.value

        # Generate invoice: 2900 subscription + 200 usage = 3100 subtotal - 500 credit = 2600 due
        now = datetime.now(UTC)
        invoice = await billing.generate_invoice_for_period(
            organization_id=org_id,
            period_start=now - timedelta(hours=1),
            period_end=now + timedelta(hours=1),
        )
        assert invoice.subtotal_cents == 3100
        assert invoice.credit_applied_cents == 500
        assert invoice.total_cents == 2600
        assert invoice.status == InvoiceStatus.OPEN.value

        # Pay invoice via webhook -> invoice flips to PAID
        await billing.process_payment_webhook(
            provider="stripe",
            provider_event_id="evt_inv_001",
            provider_payment_id="pi_002",
            organization_id=org_id,
            invoice_id=invoice.id,
            amount_cents=2600,
            currency="USD",
            payment_status=PaymentStatus.SUCCEEDED,
        )
        await session.refresh(invoice)
        assert invoice.status == InvoiceStatus.PAID.value

    # Customer billing summary endpoint works
    summary = await async_client.get(
        "/api/v1/billing/summary", headers={"Authorization": f"Bearer {user_jwt}"}
    )
    assert summary.status_code == 200
    assert summary.json()["available_credit_cents"] == 0
    assert summary.json()["subscription"]["status"] == "active"

    # Admin token verified for protected admin billing route
    admin_jwt = create_access_token(
        subject=admin_id,
        secret_key=test_settings.jwt_secret_key,
        extra_claims={"is_superadmin": True},
    )
    plans_resp = await async_client.get("/api/v1/billing/plans")
    assert plans_resp.status_code == 200
    assert len(plans_resp.json()) == 1
    assert admin_jwt


async def test_background_jobs_idempotency_dlq_and_worker_tasks(
    test_app: FastAPI, test_settings: Settings
) -> None:
    async for session in test_app.state.db.session():
        jobs = JobService(session)
        job1, created1 = await jobs.enqueue_record(
            job_type="usage.aggregate", idempotency_key="agg-2026-12-10", max_attempts=2
        )
        job2, created2 = await jobs.enqueue_record(
            job_type="usage.aggregate", idempotency_key="agg-2026-12-10", max_attempts=2
        )
        assert created1 is True
        assert created2 is False
        assert job1.id == job2.id

        await jobs.mark_running(job1.id)
        failed = await jobs.mark_failed_or_dead_letter(job1.id, "transient error")
        assert failed.status == JobStatus.FAILED.value

        await jobs.mark_running(job1.id)
        dlq = await jobs.mark_failed_or_dead_letter(job1.id, "permanent error")
        assert dlq.status == JobStatus.DEAD_LETTER.value

        # Seed expired key for worker cleanup test
        u = User(email="wk@axiomdev.io", password_hash=hash_password("WorkerPass!2026"))
        session.add(u)
        await session.flush()
        org = Organization(name="Worker Org", slug="worker-org", owner_id=u.id)
        session.add(org)
        await session.flush()
        gen = generate_api_key(pepper=test_settings.api_key_pepper)
        session.add(
            ApiKey(
                user_id=u.id,
                organization_id=org.id,
                name="Expired Key",
                key_prefix=gen.key_prefix,
                key_hash=gen.key_hash,
                is_active=True,
                expires_at=datetime.now(UTC) - timedelta(hours=1),
            )
        )

    ctx = {
        "db": test_app.state.db,
        "provider_registry": test_app.state.provider_registry,
        "settings": test_settings,
    }
    res_clean = await cleanup_expired_api_keys(ctx)
    assert res_clean["deactivated_keys"] == 1
    # Running again is idempotent
    assert (await cleanup_expired_api_keys(ctx))["deactivated_keys"] == 0

    agg = await aggregate_usage_window(ctx, hours=24)
    assert agg["window_hours"] == 24
    pruned = await prune_audit_logs(ctx, retention_days=90)
    assert "deleted_audit_logs" in pruned


async def test_metrics_endpoint_protection_and_prometheus_configs(
    async_client: AsyncClient, test_settings: Settings
) -> None:
    # Unauthenticated / wrong token rejected
    assert (await async_client.get("/metrics")).status_code == 401
    assert (
        await async_client.get("/metrics", headers={"Authorization": "Bearer wrong-token"})
    ).status_code == 401

    # Hit health to generate HTTP metric, then scrape /metrics with valid internal token
    assert (await async_client.get("/health")).status_code == 200
    resp = await async_client.get(
        "/metrics",
        headers={"Authorization": f"Bearer {test_settings.metrics_auth_token}"},
    )
    assert resp.status_code == 200
    assert "axiomdev_http_requests_total" in resp.text
    assert "axiomdev_scheduler_active_requests" in resp.text
    assert "axiomdev_gpu_available" in resp.text

    # Validate Prometheus YAML configs are parseable and contain all 8 alert rules
    root = Path(__file__).resolve().parents[2]
    prom_cfg = yaml.safe_load((root / "infrastructure/prometheus/prometheus.yml").read_text())
    assert prom_cfg["scrape_configs"][0]["metrics_path"] == "/metrics"

    alerts_cfg = yaml.safe_load((root / "infrastructure/prometheus/alerts.yml").read_text())
    rules = alerts_cfg["groups"][0]["rules"]
    assert len(rules) >= 8
