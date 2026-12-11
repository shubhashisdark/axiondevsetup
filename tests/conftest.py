"""Shared pytest fixtures for AxiomDev tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import fakeredis.aioredis
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.database.base import Base
from app.main import create_app


@pytest.fixture
def test_settings() -> Settings:
    """Return isolated test settings that never read production .env files."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        app_debug=False,
        app_log_level="WARNING",
        jwt_secret_key="test-jwt-secret-key-with-sufficient-entropy-123456",
        api_key_pepper="test-api-key-pepper-with-sufficient-entropy-123456",
        metrics_auth_token="test-metrics-token-123456",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/15",
        max_request_body_bytes=4096,
    )


@pytest.fixture
async def fake_redis() -> AsyncIterator[fakeredis.aioredis.FakeRedis]:
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
async def test_app(
    test_settings: Settings, fake_redis: fakeredis.aioredis.FakeRedis
) -> AsyncIterator[FastAPI]:
    """Create a FastAPI app with initialized in-memory database tables and FakeRedis."""
    app = create_app(settings=test_settings, redis_client=fake_redis)
    async with app.state.db.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield app
    finally:
        await app.state.provider_registry.close_all()
        await app.state.db.dispose()


@pytest.fixture
async def async_client(test_app: FastAPI) -> AsyncIterator[AsyncClient]:
    """Provide an ASGI HTTPX async client bound to a fresh FastAPI app."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
