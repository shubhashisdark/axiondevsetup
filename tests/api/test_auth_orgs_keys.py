"""Phase 7 & 8 API tests: Auth, JWT rotation, API keys, Organizations, RBAC, tenant isolation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import select

from app.core.exceptions import AuthenticationError
from app.database.models.auth import ApiKey
from app.modules.api_keys.service import ApiKeyService

pytestmark = pytest.mark.api


async def _register(
    client: AsyncClient, email: str, password: str = "StrongPass!2026", name: str = "Dev User"
) -> dict:
    resp = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": name},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def test_register_login_me_refresh_and_logout_lifecycle(async_client: AsyncClient) -> None:
    reg = await _register(async_client, "alice@axiomdev.io", name="Alice")
    assert reg["user"]["email"] == "alice@axiomdev.io"
    assert reg["default_organization_id"] is not None

    # Duplicate registration rejected
    dup = await async_client.post(
        "/api/v1/auth/register",
        json={"email": "alice@axiomdev.io", "password": "StrongPass!2026"},
    )
    assert dup.status_code == 409

    # /users/me requires valid JWT
    me = await async_client.get(
        "/api/v1/users/me", headers={"Authorization": f"Bearer {reg['access_token']}"}
    )
    assert me.status_code == 200
    assert me.json()["email"] == "alice@axiomdev.io"

    # Bad password rejected
    bad_login = await async_client.post(
        "/api/v1/auth/login",
        json={"email": "alice@axiomdev.io", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # Valid login + refresh rotation
    login = await async_client.post(
        "/api/v1/auth/login",
        json={"email": "alice@axiomdev.io", "password": "StrongPass!2026"},
    )
    assert login.status_code == 200
    refresh_1 = login.json()["refresh_token"]

    refreshed = await async_client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_1})
    assert refreshed.status_code == 200
    refresh_2 = refreshed.json()["refresh_token"]
    assert refresh_2 != refresh_1

    # Reusing rotated refresh token fails
    reused = await async_client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_1})
    assert reused.status_code == 401

    # Logout revokes refresh_2
    logout = await async_client.post("/api/v1/auth/logout", json={"refresh_token": refresh_2})
    assert logout.status_code == 204
    after_logout = await async_client.post(
        "/api/v1/auth/refresh", json={"refresh_token": refresh_2}
    )
    assert after_logout.status_code == 401


async def test_api_key_lifecycle_hashing_expiry_and_revocation(
    async_client: AsyncClient, test_app: FastAPI
) -> None:
    reg = await _register(async_client, "bob@axiomdev.io", name="Bob")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    create_resp = await async_client.post(
        "/api/v1/keys",
        headers=headers,
        json={"name": "VS Code Extension", "scopes": ["inference:chat", "models:read"]},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    raw_key = created["api_key"]
    key_id = created["id"]
    assert raw_key.startswith("axm_live_")

    # List keys must never return raw secret key or hash
    list_resp = await async_client.get("/api/v1/keys", headers=headers)
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert "api_key" not in items[0]
    assert "key_hash" not in items[0]
    assert raw_key not in list_resp.text

    # Customer API key must NOT work on dashboard JWT endpoints
    key_on_me = await async_client.get(
        "/api/v1/users/me", headers={"Authorization": f"Bearer {raw_key}"}
    )
    assert key_on_me.status_code == 401

    # Verify DB stores hash, never raw key, and authenticate_raw_key works
    async for session in test_app.state.db.session():
        db_key = (
            await session.execute(select(ApiKey).where(ApiKey.id == UUID(key_id)))
        ).scalar_one()
        assert db_key.key_hash != raw_key
        assert raw_key not in db_key.key_hash

        service = ApiKeyService(session, test_app.state.settings)
        principal = await service.authenticate_raw_key(raw_key)
        assert principal.api_key_id == db_key.id
        assert "inference:chat" in principal.scopes

        # Test expiry rejection
        db_key.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        await session.flush()
        with pytest.raises(AuthenticationError) as exp_err:
            await service.authenticate_raw_key(raw_key)
        assert exp_err.value.code == "expired_api_key"
        db_key.expires_at = None
        await session.flush()

    # Revoke key via API -> immediate authentication rejection
    del_resp = await async_client.delete(f"/api/v1/keys/{key_id}", headers=headers)
    assert del_resp.status_code == 204

    async for session in test_app.state.db.session():
        service = ApiKeyService(session, test_app.state.settings)
        with pytest.raises(AuthenticationError) as rev_err:
            await service.authenticate_raw_key(raw_key)
        assert rev_err.value.code == "revoked_api_key"


async def test_organizations_rbac_invitations_and_tenant_isolation(
    async_client: AsyncClient,
) -> None:
    owner = await _register(async_client, "owner@org-a.io", name="Owner A")
    viewer = await _register(async_client, "viewer@org-a.io", name="Viewer A")
    outsider = await _register(async_client, "outsider@org-b.io", name="Outsider B")

    owner_hdr = {"Authorization": f"Bearer {owner['access_token']}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer['access_token']}"}
    outsider_hdr = {"Authorization": f"Bearer {outsider['access_token']}"}

    org_a_id = owner["default_organization_id"]

    # Owner creates a project and an API key in Org A
    proj_resp = await async_client.post(
        f"/api/v1/organizations/{org_a_id}/projects",
        headers=owner_hdr,
        json={"name": "Inference Prod"},
    )
    assert proj_resp.status_code == 201

    owner_key_resp = await async_client.post(
        "/api/v1/keys",
        headers=owner_hdr,
        json={"name": "Org A Prod Key", "organization_id": org_a_id},
    )
    assert owner_key_resp.status_code == 201
    org_a_key_id = owner_key_resp.json()["id"]

    # Tenant isolation: Outsider B cannot access Org A's org, projects, members, or keys
    assert (
        await async_client.get(f"/api/v1/organizations/{org_a_id}", headers=outsider_hdr)
    ).status_code == 403
    assert (
        await async_client.get(f"/api/v1/organizations/{org_a_id}/projects", headers=outsider_hdr)
    ).status_code == 403
    assert (
        await async_client.get(f"/api/v1/organizations/{org_a_id}/members", headers=outsider_hdr)
    ).status_code == 403
    assert (
        await async_client.delete(f"/api/v1/keys/{org_a_key_id}", headers=outsider_hdr)
    ).status_code == 404

    # Owner invites viewer@org-a.io as viewer
    inv_resp = await async_client.post(
        f"/api/v1/organizations/{org_a_id}/invitations",
        headers=owner_hdr,
        json={"email": "viewer@org-a.io", "role": "viewer"},
    )
    assert inv_resp.status_code == 201
    inv_token = inv_resp.json()["invitation_token"]

    # Outsider cannot accept someone else's invitation
    bad_accept = await async_client.post(
        "/api/v1/invitations/accept", headers=outsider_hdr, json={"token": inv_token}
    )
    assert bad_accept.status_code == 403

    # Viewer accepts invitation
    ok_accept = await async_client.post(
        "/api/v1/invitations/accept", headers=viewer_hdr, json={"token": inv_token}
    )
    assert ok_accept.status_code == 200
    assert ok_accept.json()["role"] == "viewer"

    # Viewer can read org & projects, but CANNOT create projects, create API keys, or update org
    assert (
        await async_client.get(f"/api/v1/organizations/{org_a_id}/projects", headers=viewer_hdr)
    ).status_code == 200
    assert (
        await async_client.post(
            f"/api/v1/organizations/{org_a_id}/projects",
            headers=viewer_hdr,
            json={"name": "Unauthorized"},
        )
    ).status_code == 403
    assert (
        await async_client.post(
            "/api/v1/keys",
            headers=viewer_hdr,
            json={"name": "Viewer Key", "organization_id": org_a_id},
        )
    ).status_code == 403
    assert (
        await async_client.patch(
            f"/api/v1/organizations/{org_a_id}", headers=viewer_hdr, json={"name": "Hacked"}
        )
    ).status_code == 403

    # Promote viewer to developer: can now create keys, still cannot update org
    promote = await async_client.patch(
        f"/api/v1/organizations/{org_a_id}/members/{viewer['user']['id']}",
        headers=owner_hdr,
        json={"role": "developer"},
    )
    assert promote.status_code == 200
    assert (
        await async_client.post(
            "/api/v1/keys",
            headers=viewer_hdr,
            json={"name": "Dev Key", "organization_id": org_a_id},
        )
    ).status_code == 201
    assert (
        await async_client.patch(
            f"/api/v1/organizations/{org_a_id}",
            headers=viewer_hdr,
            json={"name": "Still Forbidden"},
        )
    ).status_code == 403
