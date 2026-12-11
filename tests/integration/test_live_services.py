"""Opt-in live integration tests for real PostgreSQL, Redis, and Ollama services.

Set environment variables to execute against live infrastructure:
  AXIOMDEV_LIVE_POSTGRES_URL=postgresql+asyncpg://...
  AXIOMDEV_LIVE_REDIS_URL=redis://localhost:6379/0
  AXIOMDEV_LIVE_OLLAMA_URL=http://127.0.0.1:11434
"""

from __future__ import annotations

import os

import pytest
from redis.asyncio import Redis

from app.core.config import Settings
from app.database.session import DatabaseManager
from app.modules.providers.ollama import OllamaProvider
from app.modules.providers.schemas import ProviderConfig
from app.modules.quotas.service import EffectiveQuota, RedisRateLimiter

pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    not os.environ.get("AXIOMDEV_LIVE_POSTGRES_URL"),
    reason="AXIOMDEV_LIVE_POSTGRES_URL not configured",
)
async def test_live_postgres_connectivity() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=os.environ["AXIOMDEV_LIVE_POSTGRES_URL"],
    )
    db = DatabaseManager(settings)
    try:
        ok, detail = await db.health_check()
        assert ok is True, detail
    finally:
        await db.dispose()


@pytest.mark.skipif(
    not os.environ.get("AXIOMDEV_LIVE_REDIS_URL"),
    reason="AXIOMDEV_LIVE_REDIS_URL not configured",
)
async def test_live_redis_lua_rate_limiter() -> None:
    client = Redis.from_url(os.environ["AXIOMDEV_LIVE_REDIS_URL"], decode_responses=True)
    limiter = RedisRateLimiter(client, fail_closed=True)
    try:
        ok, detail = await limiter.ping()
        assert ok is True, detail
        quota = EffectiveQuota(
            rpm_limit=100,
            rph_limit=1000,
            rpd_limit=10000,
            concurrent_limit=10,
            monthly_token_quota=1_000_000,
            max_input_tokens=8192,
            max_output_tokens=2048,
        )
        decision = await limiter.check_and_increment_windows(
            scope_key="live-test-scope", quota=quota
        )
        assert decision.limit == 100
    finally:
        await client.aclose()


@pytest.mark.skipif(
    not os.environ.get("AXIOMDEV_LIVE_OLLAMA_URL"),
    reason="AXIOMDEV_LIVE_OLLAMA_URL not configured",
)
async def test_live_ollama_health_and_discovery() -> None:
    provider = OllamaProvider(
        ProviderConfig(
            name="live-ollama",
            provider_type="ollama",
            base_url=os.environ["AXIOMDEV_LIVE_OLLAMA_URL"],
            allow_private_urls=True,
        )
    )
    try:
        health = await provider.health_check()
        assert health.healthy is True, health.detail
    finally:
        await provider.close()
