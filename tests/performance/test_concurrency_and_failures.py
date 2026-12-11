"""Phase 18 Performance & Failure Tests: concurrent bursts, saturation, DB/provider failures."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.config import Settings
from app.core.security import create_access_token, hash_password
from app.database.models.auth import User
from app.modules.providers.schemas import ProviderConfig
from app.modules.scheduling.scheduler import LocalAsyncScheduler

pytestmark = pytest.mark.performance


async def test_concurrent_requests_and_queue_saturation_backpressure(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            await asyncio.sleep(0.15)
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2:latest",
                    "message": {"role": "assistant", "content": "ok"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 5,
                    "eval_count": 2,
                },
            )
        return httpx.Response(404)

    test_app.state.scheduler = LocalAsyncScheduler(
        max_concurrent_per_model=2,
        max_concurrent_per_gpu=2,
        max_queue_size=1,
        queue_timeout_seconds=1.0,
    )
    test_app.state.provider_registry.register_from_config(
        ProviderConfig(
            name="perf-ollama",
            provider_type="ollama",
            base_url="http://127.0.0.1:11434",
            allow_private_urls=True,
        ),
        transport=httpx.MockTransport(slow_handler),
    )

    async for session in test_app.state.db.session():
        admin = User(
            email="perf-admin@axiomdev.io",
            password_hash=hash_password("SuperAdmin!2026"),
            is_superadmin=True,
        )
        session.add(admin)
        await session.flush()
        admin_id = str(admin.id)

    admin_hdr = {
        "Authorization": "Bearer "
        + create_access_token(
            subject=admin_id,
            secret_key=test_settings.jwt_secret_key,
            extra_claims={"is_superadmin": True},
        )
    }
    prov = (
        await async_client.post(
            "/api/v1/admin/providers",
            headers=admin_hdr,
            json={
                "name": "perf-ollama",
                "provider_type": "ollama",
                "base_url": "http://127.0.0.1:11434",
            },
        )
    ).json()
    await async_client.post(
        "/api/v1/admin/models",
        headers=admin_hdr,
        json={
            "model_id": "axiom/perf-model",
            "display_name": "Perf Model",
            "provider_id": prov["id"],
            "provider_model_id": "llama3.2:latest",
        },
    )

    reg = (
        await async_client.post(
            "/api/v1/auth/register",
            json={"email": "perf@axiomdev.io", "password": "StrongPass!2026"},
        )
    ).json()
    key = (
        await async_client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {reg['access_token']}"},
            json={"name": "Perf Key", "rate_limit_rpm": 1000},
        )
    ).json()["api_key"]
    hdr = {"Authorization": f"Bearer {key}"}

    async def call_once(i: int) -> int:
        resp = await async_client.post(
            "/v1/chat/completions",
            headers=hdr,
            json={
                "model": "axiom/perf-model",
                "messages": [{"role": "user", "content": f"req {i}"}],
            },
        )
        return resp.status_code

    # 5 simultaneous requests with max_concurrent=2 and max_queue=1 trigger 503 overload
    statuses = await asyncio.gather(*(call_once(i) for i in range(5)))
    assert 200 in statuses
    assert 503 in statuses
    assert test_app.state.scheduler.stats().active_requests == 0
    assert test_app.state.scheduler.stats().queued_requests == 0


async def test_database_failure_degrades_readiness_cleanly(
    async_client: AsyncClient, test_app: FastAPI
) -> None:
    async def broken_db_probe() -> tuple[bool, str]:
        return False, "database_unavailable:OperationalError"

    test_app.state.readiness_probes["database"] = broken_db_probe
    resp = await async_client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["checks"]["database"]["status"] == "unhealthy"
    assert json.loads(resp.text)["checks"]["database"]["detail"].startswith("database_unavailable")
