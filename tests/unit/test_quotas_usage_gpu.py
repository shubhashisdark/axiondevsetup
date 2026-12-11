"""Phase 11 & 12 tests: Redis rate limiting, fail-closed safety, usage math, GPU monitor, admin."""

from __future__ import annotations

from uuid import UUID

import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings
from app.core.exceptions import AxiomError, QuotaExceededError, RateLimitError
from app.core.security import create_access_token, hash_password
from app.database.models.auth import User
from app.database.models.billing import PricingRule
from app.database.models.org import Organization
from app.database.models.usage import RequestStatus
from app.modules.gpu.monitor import GpuMonitor, parse_nvidia_smi_csv
from app.modules.quotas.service import EffectiveQuota, RedisRateLimiter
from app.modules.usage.service import UsageService, calculate_cost_micro_usd

pytestmark = pytest.mark.unit


async def test_rate_limiter_rpm_concurrent_monthly_quota_and_fail_closed() -> None:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    limiter = RedisRateLimiter(redis, fail_closed=True)
    quota = EffectiveQuota(
        rpm_limit=2,
        rph_limit=10,
        rpd_limit=100,
        concurrent_limit=1,
        monthly_token_quota=500,
        max_input_tokens=1000,
        max_output_tokens=1000,
    )
    try:
        d1 = await limiter.check_and_increment_windows(scope_key="key:1", quota=quota)
        assert d1.remaining == 1
        d2 = await limiter.check_and_increment_windows(scope_key="key:1", quota=quota)
        assert d2.remaining == 0

        with pytest.raises(RateLimitError) as rl_err:
            await limiter.check_and_increment_windows(scope_key="key:1", quota=quota)
        assert "Retry-After" in rl_err.value.headers

        assert await limiter.acquire_concurrent(scope_key="key:1", limit=1) is True
        with pytest.raises(RateLimitError):
            await limiter.acquire_concurrent(scope_key="key:1", limit=1)
        await limiter.release_concurrent(scope_key="key:1")
        assert await limiter.acquire_concurrent(scope_key="key:1", limit=1) is True
        await limiter.release_concurrent(scope_key="key:1")

        await limiter.record_tokens_used(scope_key="org:1", tokens=450)
        with pytest.raises(QuotaExceededError):
            await limiter.check_monthly_token_quota(
                scope_key="org:1", monthly_limit=500, estimated_input_tokens=100
            )
    finally:
        await redis.aclose()

    # Redis unavailable -> fail-closed returns 503 instead of bypassing rate limit
    class BrokenRedis:
        async def eval(self, *_args: object, **_kwargs: object) -> object:
            raise RedisConnectionError("redis down")

    broken_limiter = RedisRateLimiter(BrokenRedis(), fail_closed=True)  # type: ignore[arg-type]
    with pytest.raises(AxiomError) as err:
        await broken_limiter.check_and_increment_windows(scope_key="key:2", quota=quota)
    assert err.value.status_code == 503


def test_integer_pricing_and_nvidia_smi_parsing() -> None:
    # 500k input @ $1.00/1M (1_000_000 micro-USD) + 250k output @ $2.00/1M (2_000_000 micro-USD)
    # = 500_000 + 500_000 = 1_000_000 micro-USD ($1.00 exact)
    cost = calculate_cost_micro_usd(
        input_tokens=500_000,
        output_tokens=250_000,
        input_price_micro_usd_per_1m=1_000_000,
        output_price_micro_usd_per_1m=2_000_000,
    )
    assert cost == 1_000_000

    csv_output = "0, NVIDIA RTX 4090, GPU-1234-abcd, 24564, 12000, 12564, 65, 49, 68, 310.50\n"
    devices = parse_nvidia_smi_csv(csv_output)
    assert len(devices) == 1
    assert devices[0].name == "NVIDIA RTX 4090"
    assert devices[0].total_vram_mb == 24564
    assert devices[0].used_vram_mb == 12000
    assert devices[0].temperature_c == 68.0
    assert devices[0].power_watts == 310.5


async def test_gpu_monitor_graceful_when_no_gpu() -> None:
    monitor = GpuMonitor(enabled=True, command_timeout_seconds=1.0)
    snapshot = await monitor.collect_once()
    assert snapshot.collected_at
    assert isinstance(snapshot.to_dict()["device_count"], int)


async def test_usage_recording_and_admin_endpoint_security(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    # Regular user cannot access /api/v1/admin/*
    reg = await async_client.post(
        "/api/v1/auth/register",
        json={"email": "regular@axiomdev.io", "password": "StrongPass!2026"},
    )
    user_token = reg.json()["access_token"]
    org_id = reg.json()["default_organization_id"]

    for admin_path in ("/api/v1/admin/gpu", "/api/v1/admin/system", "/api/v1/admin/runtime-status"):
        denied = await async_client.get(
            admin_path, headers={"Authorization": f"Bearer {user_token}"}
        )
        assert denied.status_code == 403

    # Create superadmin user in DB and verify admin endpoints work
    async for session in test_app.state.db.session():
        admin = User(
            email="superadmin@axiomdev.io",
            password_hash=hash_password("SuperAdmin!2026"),
            is_superadmin=True,
            is_active=True,
        )
        session.add(admin)
        await session.flush()
        admin_id = str(admin.id)

        # Add a pricing rule & usage record for regular user's org
        session.add(
            PricingRule(
                model_id="llama3.2:latest",
                input_price_micro_usd_per_1m=1_000_000,
                output_price_micro_usd_per_1m=2_000_000,
            )
        )
        await session.flush()
        org = await session.get(Organization, UUID(org_id))
        assert org is not None
        await UsageService(session).record_inference_event(
            request_id="req_usage_1",
            organization_id=org.id,
            user_id=None,
            project_id=None,
            api_key_id=None,
            model_id="llama3.2:latest",
            model_pk=None,
            endpoint="/v1/chat/completions",
            is_streaming=False,
            status=RequestStatus.COMPLETED.value,
            http_status=200,
            input_tokens=1000,
            output_tokens=500,
            tokens_estimated=False,
            duration_ms=145.5,
            ttft_ms=42.0,
        )

    admin_token = create_access_token(
        subject=admin_id,
        secret_key=test_settings.jwt_secret_key,
        extra_claims={"is_superadmin": True},
    )
    admin_hdr = {"Authorization": f"Bearer {admin_token}"}
    assert (await async_client.get("/api/v1/admin/gpu", headers=admin_hdr)).status_code == 200
    sys_resp = await async_client.get("/api/v1/admin/system", headers=admin_hdr)
    assert sys_resp.status_code == 200
    assert sys_resp.json()["dependencies"]["database"]["healthy"] is True
    assert sys_resp.json()["dependencies"]["redis"]["healthy"] is True
    rt_resp = await async_client.get("/api/v1/admin/runtime-status", headers=admin_hdr)
    assert rt_resp.status_code == 200

    # Regular user queries /api/v1/usage/summary and sees exact cost = (1000*1M + 500*2M)/1M = 2000
    summary = await async_client.get(
        "/api/v1/usage/summary", headers={"Authorization": f"Bearer {user_token}"}
    )
    assert summary.status_code == 200
    body = summary.json()
    assert body["total_requests"] == 1
    assert body["total_tokens"] == 1500
    assert body["total_cost_micro_usd"] == 2000
