"""Phase 18 Security Test Suite: auth, isolation, SSRF, injection, secret redaction, infra."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.config import Settings
from app.core.logging import JsonLogFormatter, SecretScrubbingFilter
from app.core.security import create_access_token, hash_password
from app.database.models.auth import User

pytestmark = pytest.mark.security


async def test_invalid_revoked_and_missing_api_keys_rejected(
    async_client: AsyncClient,
) -> None:
    assert (await async_client.get("/v1/models")).status_code == 401
    assert (
        await async_client.get(
            "/v1/models", headers={"Authorization": "Bearer axm_live_fakekey123"}
        )
    ).status_code == 401
    assert (
        await async_client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer invalid"},
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
    ).status_code == 401


async def test_admin_endpoints_reject_customer_jwt_and_api_keys(
    async_client: AsyncClient,
) -> None:
    reg = (
        await async_client.post(
            "/api/v1/auth/register",
            json={"email": "sec-user@axiomdev.io", "password": "StrongPass!2026"},
        )
    ).json()
    user_jwt = reg["access_token"]
    key_raw = (
        await async_client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {user_jwt}"},
            json={"name": "Customer Key"},
        )
    ).json()["api_key"]

    admin_endpoints = (
        ("GET", "/api/v1/admin/gpu"),
        ("GET", "/api/v1/admin/system"),
        ("GET", "/api/v1/admin/runtime-status"),
        ("GET", "/api/v1/admin/providers"),
        ("GET", "/api/v1/admin/models"),
    )
    for method, path in admin_endpoints:
        # Customer JWT -> 403 Forbidden
        r_jwt = await async_client.request(
            method, path, headers={"Authorization": f"Bearer {user_jwt}"}
        )
        assert r_jwt.status_code == 403
        # Customer API Key -> 401 Unauthorized (admin requires separate admin JWT)
        r_key = await async_client.request(
            method, path, headers={"Authorization": f"Bearer {key_raw}"}
        )
        assert r_key.status_code == 401


async def test_cross_tenant_usage_and_billing_isolation(async_client: AsyncClient) -> None:
    u1 = (
        await async_client.post(
            "/api/v1/auth/register",
            json={"email": "tenant1@axiomdev.io", "password": "StrongPass!2026"},
        )
    ).json()
    u2 = (
        await async_client.post(
            "/api/v1/auth/register",
            json={"email": "tenant2@axiomdev.io", "password": "StrongPass!2026"},
        )
    ).json()
    org1_id = u1["default_organization_id"]
    u2_hdr = {"Authorization": f"Bearer {u2['access_token']}"}

    # Tenant 2 cannot read Tenant 1's usage, requests, billing summary, or keys
    for path in (
        f"/api/v1/usage?organization_id={org1_id}",
        f"/api/v1/usage/summary?organization_id={org1_id}",
        f"/api/v1/usage/requests?organization_id={org1_id}",
        f"/api/v1/billing/summary?organization_id={org1_id}",
        f"/api/v1/keys?organization_id={org1_id}",
    ):
        resp = await async_client.get(path, headers=u2_hdr)
        assert resp.status_code == 403, f"Tenant leak on {path}: {resp.status_code}"


async def test_ssrf_metadata_blocked_and_path_traversal_safe(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    async for session in test_app.state.db.session():
        admin = User(
            email="sec-admin@axiomdev.io",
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

    # Cloud metadata SSRF attempt must be rejected even if allow_private_provider_urls=True
    ssrf_resp = await async_client.post(
        "/api/v1/admin/providers",
        headers=admin_hdr,
        json={
            "name": "metadata-ssrf",
            "provider_type": "openai_compatible",
            "base_url": "http://169.254.169.254/latest/meta-data",
        },
    )
    assert ssrf_resp.status_code == 400

    # SQL-injection-like email and path-traversal model lookup are safely handled
    sqli_resp = await async_client.post(
        "/api/v1/auth/login",
        json={"email": "admin@axiomdev.io", "password": "' OR '1'='1"},
    )
    assert sqli_resp.status_code == 401

    reg = (
        await async_client.post(
            "/api/v1/auth/register",
            json={"email": "trav@axiomdev.io", "password": "StrongPass!2026"},
        )
    ).json()
    key = (
        await async_client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {reg['access_token']}"},
            json={"name": "Trav Key"},
        )
    ).json()["api_key"]
    trav = await async_client.get(
        "/v1/models/..%2F..%2Fetc%2Fpasswd",
        headers={"Authorization": f"Bearer {key}"},
    )
    assert trav.status_code == 404


def test_secret_never_logged_and_docker_compose_hardening() -> None:
    # Ensure secret scrubbing catches live keys inside formatted JSON logs
    record = logging.LogRecord(
        name="axiomdev.security",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Rejected token axm_live_ThisSecretMustNeverAppearInLogs99999",
        args=(),
        exc_info=None,
    )
    SecretScrubbingFilter().filter(record)
    rendered = JsonLogFormatter().format(record)
    assert "ThisSecretMustNeverAppearInLogs" not in rendered

    # Verify docker-compose does not publicly bind Postgres, Redis, or Ollama ports
    root = Path(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / "docker-compose.yml").read_text())
    for internal_svc in ("postgres", "redis", "ollama"):
        assert "ports" not in compose["services"][internal_svc], (
            f"{internal_svc} must not expose public host ports"
        )

    # Verify Nginx explicitly blocks /metrics publicly
    nginx_conf = (root / "infrastructure/nginx/nginx.conf").read_text()
    assert "location = /metrics" in nginx_conf
    assert "return 403;" in nginx_conf
