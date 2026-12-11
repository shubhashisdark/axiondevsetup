"""Phase 5 & 6 API tests: OpenAI-compatible endpoints, SSE streaming, limits, and failures."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings
from app.core.security import create_access_token, hash_password
from app.database.models.auth import User
from app.modules.providers.schemas import ProviderConfig

pytestmark = pytest.mark.api


def _make_ollama_mock_transport(*, fail_mode: str | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if fail_mode == "offline":
            raise httpx.ConnectError("Connection refused to http://127.0.0.1:11434")
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3.2:latest"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            if body.get("stream"):
                ndjson = "\n".join(
                    [
                        json.dumps(
                            {"message": {"role": "assistant", "content": "Axiom"}, "done": False}
                        ),
                        json.dumps(
                            {"message": {"role": "assistant", "content": "Dev!"}, "done": False}
                        ),
                        json.dumps(
                            {
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "stop",
                                "prompt_eval_count": 14,
                                "eval_count": 6,
                            }
                        ),
                    ]
                )
                return httpx.Response(200, content=ndjson.encode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Hello from AxiomDev!"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 11,
                    "eval_count": 5,
                },
            )
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "response": " completed world",
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 4,
                    "eval_count": 3,
                },
            )
        if request.url.path == "/api/embed":
            return httpx.Response(
                200,
                json={
                    "model": "nomic-embed-text",
                    "embeddings": [[0.25, 0.75]],
                    "prompt_eval_count": 5,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def _bootstrap_env(
    client: AsyncClient,
    app: FastAPI,
    settings: Settings,
    *,
    fail_mode: str | None = None,
    key_rpm: int | None = None,
) -> dict[str, Any]:
    # Register mock Ollama provider client under name "ollama-test"
    app.state.provider_registry.register_from_config(
        ProviderConfig(
            name="ollama-test",
            provider_type="ollama",
            base_url="http://127.0.0.1:11434",
            allow_private_urls=True,
        ),
        transport=_make_ollama_mock_transport(fail_mode=fail_mode),
    )

    # Create superadmin in DB
    async for session in app.state.db.session():
        admin = User(
            email=f"admin-{fail_mode or 'ok'}-{key_rpm or 0}@axiomdev.io",
            password_hash=hash_password("SuperAdmin!2026"),
            is_superadmin=True,
            is_active=True,
        )
        session.add(admin)
        await session.flush()
        admin_id = str(admin.id)

    admin_jwt = create_access_token(
        subject=admin_id,
        secret_key=settings.jwt_secret_key,
        extra_claims={"is_superadmin": True},
    )
    admin_hdr = {"Authorization": f"Bearer {admin_jwt}"}

    prov_resp = await client.post(
        "/api/v1/admin/providers",
        headers=admin_hdr,
        json={
            "name": "ollama-test",
            "provider_type": "ollama",
            "base_url": "http://127.0.0.1:11434",
        },
    )
    assert prov_resp.status_code == 201, prov_resp.text
    provider_id = prov_resp.json()["id"]

    chat_model_resp = await client.post(
        "/api/v1/admin/models",
        headers=admin_hdr,
        json={
            "model_id": "axiom/llama3.2",
            "display_name": "Llama 3.2",
            "provider_id": provider_id,
            "provider_model_id": "llama3.2:latest",
            "capabilities": {
                "chat": True,
                "completions": True,
                "embeddings": False,
                "streaming": True,
                "tools": False,
                "response_format": True,
                "seed": True,
            },
        },
    )
    assert chat_model_resp.status_code == 201, chat_model_resp.text
    chat_model_pk = chat_model_resp.json()["id"]

    await client.post(
        f"/api/v1/admin/models/{chat_model_pk}/aliases",
        headers=admin_hdr,
        json={"alias": "gpt-4o-mini"},
    )

    emb_model_resp = await client.post(
        "/api/v1/admin/models",
        headers=admin_hdr,
        json={
            "model_id": "axiom/nomic-embed",
            "display_name": "Nomic Embed",
            "provider_id": provider_id,
            "provider_model_id": "nomic-embed-text",
            "capabilities": {
                "chat": False,
                "completions": False,
                "embeddings": True,
                "streaming": False,
                "tools": False,
                "response_format": False,
            },
        },
    )
    assert emb_model_resp.status_code == 201

    # Register customer & create API key
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "dev@customer.io", "password": "StrongPass!2026", "full_name": "Dev"},
    )
    assert reg.status_code == 201
    user_jwt = reg.json()["access_token"]
    key_payload: dict[str, Any] = {
        "name": "SDK Key",
        "scopes": [
            "inference:chat",
            "inference:completions",
            "inference:embeddings",
            "models:read",
        ],
    }
    if key_rpm is not None:
        key_payload["rate_limit_rpm"] = key_rpm
    key_resp = await client.post(
        "/api/v1/keys",
        headers={"Authorization": f"Bearer {user_jwt}"},
        json=key_payload,
    )
    assert key_resp.status_code == 201
    return {
        "api_key": key_resp.json()["api_key"],
        "key_id": key_resp.json()["id"],
        "user_jwt": user_jwt,
        "admin_jwt": admin_jwt,
    }


async def test_openai_models_chat_completions_embeddings_and_streaming(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    ctx = await _bootstrap_env(async_client, test_app, test_settings)
    key_hdr = {"Authorization": f"Bearer {ctx['api_key']}"}
    jwt_hdr = {"Authorization": f"Bearer {ctx['user_jwt']}"}

    # 1. Unauthenticated rejected
    assert (await async_client.get("/v1/models")).status_code == 401

    # 2. List & retrieve models (never exposing internal provider URLs)
    models_resp = await async_client.get("/v1/models", headers=key_hdr)
    assert models_resp.status_code == 200
    assert "127.0.0.1:11434" not in models_resp.text
    ids = {m["id"] for m in models_resp.json()["data"]}
    assert ids == {"axiom/llama3.2", "axiom/nomic-embed"}

    alias_resp = await async_client.get("/v1/models/gpt-4o-mini", headers=key_hdr)
    assert alias_resp.status_code == 200
    assert alias_resp.json()["id"] == "axiom/llama3.2"

    # 3. Non-streaming chat completion via alias
    chat_resp = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Say hello"}],
            "temperature": 0.3,
            "max_tokens": 128,
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    chat_body = chat_resp.json()
    assert chat_body["object"] == "chat.completion"
    assert chat_body["model"] == "axiom/llama3.2"
    assert chat_body["choices"][0]["message"]["content"] == "Hello from AxiomDev!"
    assert chat_body["usage"]["prompt_tokens"] == 11
    assert chat_body["usage"]["completion_tokens"] == 5
    assert "X-RateLimit-Limit" in chat_resp.headers

    # 4. Unsupported tools parameter explicitly rejected (400)
    bad_tools = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={
            "model": "axiom/llama3.2",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "x"}}],
        },
    )
    assert bad_tools.status_code == 400
    assert bad_tools.json()["error"]["code"] == "unsupported_parameter"

    # 5. Streaming SSE chat completion with usage chunk & [DONE]
    stream_resp = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={
            "model": "axiom/llama3.2",
            "messages": [{"role": "user", "content": "Stream test"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    data_lines = [line[6:] for line in stream_resp.text.splitlines() if line.startswith("data: ")]
    assert data_lines[-1] == "[DONE]"
    events = [json.loads(item) for item in data_lines[:-1]]
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    streamed_text = "".join(
        e["choices"][0]["delta"].get("content", "") for e in events if e["choices"]
    )
    assert streamed_text == "AxiomDev!"
    assert any(e["choices"] and e["choices"][0]["finish_reason"] == "stop" for e in events)
    usage_events = [e for e in events if "usage" in e]
    assert len(usage_events) == 1
    assert usage_events[0]["usage"]["total_tokens"] == 20

    # 6. Text completions + embeddings
    comp_resp = await async_client.post(
        "/v1/completions",
        headers=key_hdr,
        json={"model": "axiom/llama3.2", "prompt": "Hello"},
    )
    assert comp_resp.status_code == 200
    assert comp_resp.json()["choices"][0]["text"] == " completed world"

    emb_resp = await async_client.post(
        "/v1/embeddings",
        headers=key_hdr,
        json={"model": "axiom/nomic-embed", "input": "vectorize me"},
    )
    assert emb_resp.status_code == 200
    assert emb_resp.json()["data"][0]["embedding"] == [0.25, 0.75]

    # Embedding on chat-only model rejected
    bad_emb = await async_client.post(
        "/v1/embeddings",
        headers=key_hdr,
        json={"model": "axiom/llama3.2", "input": "nope"},
    )
    assert bad_emb.status_code == 400

    # 7. Usage summary recorded all completed + failed calls durably
    summary = await async_client.get("/api/v1/usage/summary", headers=jwt_hdr)
    assert summary.status_code == 200
    s_body = summary.json()
    assert s_body["successful_requests"] == 4
    assert s_body["total_tokens"] == (16 + 20 + 7 + 5)


async def test_rate_limit_429_ollama_offline_502_and_redis_fail_closed_503(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    ctx = await _bootstrap_env(async_client, test_app, test_settings, key_rpm=1)
    key_hdr = {"Authorization": f"Bearer {ctx['api_key']}"}

    # First call succeeds; second hits RPM=1 -> 429 with Retry-After
    r1 = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "axiom/llama3.2", "messages": [{"role": "user", "content": "one"}]},
    )
    assert r1.status_code == 200

    r2 = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "axiom/llama3.2", "messages": [{"role": "user", "content": "two"}]},
    )
    assert r2.status_code == 429
    assert "Retry-After" in r2.headers
    assert r2.json()["error"]["type"] == "rate_limit_error"

    # Simulate Redis outage -> fail-closed 503
    class DownRedis:
        async def eval(self, *_args: object, **_kwargs: object) -> object:
            raise RedisConnectionError("redis down")

    test_app.state.rate_limiter._redis = DownRedis()
    r_redis_down = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "axiom/llama3.2", "messages": [{"role": "user", "content": "three"}]},
    )
    assert r_redis_down.status_code == 503


async def test_ollama_offline_returns_controlled_502_without_leaking_url(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    ctx = await _bootstrap_env(async_client, test_app, test_settings, fail_mode="offline")
    key_hdr = {"Authorization": f"Bearer {ctx['api_key']}"}

    resp = await async_client.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "axiom/llama3.2", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status_code == 502
    assert "127.0.0.1" not in resp.text
    assert resp.json()["error"]["code"] == "provider_unavailable"
