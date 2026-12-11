"""Phase 17: Official OpenAI Python SDK compatibility tests against AxiomDev ASGI app."""

from __future__ import annotations

import json

import httpx
import openai
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.security import create_access_token, hash_password
from app.database.models.auth import User
from app.modules.providers.schemas import ProviderConfig

pytestmark = pytest.mark.api


def _mock_ollama() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            if body.get("stream"):
                ndjson = "\n".join(
                    [
                        json.dumps(
                            {"message": {"role": "assistant", "content": "SDK "}, "done": False}
                        ),
                        json.dumps(
                            {
                                "message": {"role": "assistant", "content": "streaming!"},
                                "done": False,
                            }
                        ),
                        json.dumps(
                            {
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "stop",
                                "prompt_eval_count": 9,
                                "eval_count": 4,
                            }
                        ),
                    ]
                )
                return httpx.Response(200, content=ndjson.encode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Official OpenAI SDK works!"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 8,
                    "eval_count": 5,
                },
            )
        if request.url.path == "/api/embed":
            return httpx.Response(
                200,
                json={
                    "model": "nomic-embed-text",
                    "embeddings": [[0.1, 0.9]],
                    "prompt_eval_count": 3,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_official_openai_python_sdk_end_to_end(
    async_client: AsyncClient, test_app: FastAPI, test_settings: Settings
) -> None:
    # Seed provider + models + customer API key
    test_app.state.provider_registry.register_from_config(
        ProviderConfig(
            name="sdk-ollama",
            provider_type="ollama",
            base_url="http://127.0.0.1:11434",
            allow_private_urls=True,
        ),
        transport=_mock_ollama(),
    )
    async for session in test_app.state.db.session():
        admin = User(
            email="sdk-admin@axiomdev.io",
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
                "name": "sdk-ollama",
                "provider_type": "ollama",
                "base_url": "http://127.0.0.1:11434",
            },
        )
    ).json()
    await async_client.post(
        "/api/v1/admin/models",
        headers=admin_hdr,
        json={
            "model_id": "axiom/llama3.2",
            "display_name": "Llama 3.2",
            "provider_id": prov["id"],
            "provider_model_id": "llama3.2:latest",
            "capabilities": {
                "chat": True,
                "completions": True,
                "embeddings": True,
                "streaming": True,
                "tools": False,
                "response_format": True,
            },
        },
    )

    reg = (
        await async_client.post(
            "/api/v1/auth/register",
            json={"email": "sdk@user.io", "password": "StrongPass!2026"},
        )
    ).json()
    key = (
        await async_client.post(
            "/api/v1/keys",
            headers={"Authorization": f"Bearer {reg['access_token']}"},
            json={
                "name": "OpenAI SDK Key",
                "scopes": [
                    "inference:chat",
                    "inference:completions",
                    "inference:embeddings",
                    "models:read",
                ],
            },
        )
    ).json()["api_key"]

    # Drive AxiomDev using the official openai.AsyncOpenAI SDK!
    sdk_http = httpx.AsyncClient(
        transport=ASGITransport(app=test_app), base_url="http://testserver"
    )
    sdk = openai.AsyncOpenAI(
        api_key=key,
        base_url="http://testserver/v1",
        http_client=sdk_http,
    )
    try:
        models_page = await sdk.models.list()
        assert any(m.id == "axiom/llama3.2" for m in models_page.data)

        completion = await sdk.chat.completions.create(
            model="axiom/llama3.2",
            messages=[{"role": "user", "content": "Hello SDK"}],
            stream=False,
        )
        assert completion.choices[0].message.content == "Official OpenAI SDK works!"
        assert completion.usage is not None
        assert completion.usage.total_tokens == 13

        stream = await sdk.chat.completions.create(
            model="axiom/llama3.2",
            messages=[{"role": "user", "content": "Stream SDK"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        pieces: list[str] = []
        final_usage = None
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                pieces.append(chunk.choices[0].delta.content)
            if chunk.usage is not None:
                final_usage = chunk.usage
        assert "".join(pieces) == "SDK streaming!"
        assert final_usage is not None
        assert final_usage.total_tokens == 13

        emb = await sdk.embeddings.create(model="axiom/llama3.2", input="hello")
        assert emb.data[0].embedding == pytest.approx([0.1, 0.9], abs=1e-6)
    finally:
        await sdk_http.aclose()
