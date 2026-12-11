"""Phase 2 foundation tests: config, logging redaction, security primitives, middleware, health."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi import APIRouter
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings
from app.core.exceptions import AuthenticationError, RateLimitError, ValidationError
from app.core.logging import JsonLogFormatter, SecretScrubbingFilter, redact_text, redact_value
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_jwt_token,
    generate_api_key,
    hash_password,
    validate_outbound_url,
    verify_api_key_hash,
    verify_password,
)
from app.main import create_app

pytestmark = pytest.mark.unit


def test_production_config_rejects_placeholder_secrets() -> None:
    with pytest.raises(PydanticValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            app_env="production",
            jwt_secret_key="dev-only-change-me-jwt-secret-key-min-32-chars",
            api_key_pepper="a" * 40,
            metrics_auth_token="b" * 32,
        )


def test_production_config_rejects_wildcard_cors_and_debug() -> None:
    with pytest.raises(PydanticValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            app_env="production",
            app_cors_origins=["*"],
            jwt_secret_key="x" * 40,
            api_key_pepper="y" * 40,
            metrics_auth_token="z" * 32,
        )

    with pytest.raises(PydanticValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            app_env="production",
            app_debug=True,
            jwt_secret_key="x" * 40,
            api_key_pepper="y" * 40,
            metrics_auth_token="z" * 32,
        )


def test_logging_redacts_api_keys_bearer_tokens_and_passwords() -> None:
    raw = (
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
        "key=axm_live_AbCdEfGhIjKlMnOpQrStUvWxYz123456 password=SuperSecret123!"
    )
    redacted = redact_text(raw)
    assert "axm_live_" not in redacted
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert "SuperSecret123!" not in redacted

    structured = redact_value({"api_key": "axm_test_1234567890", "safe": "ok"})
    assert structured["api_key"] == "[REDACTED]"
    assert structured["safe"] == "ok"

    record = logging.LogRecord(
        name="axiomdev.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Failed login for key axm_live_SecretKeyValue123456789",
        args=(),
        exc_info=None,
    )
    record.password = "plain-secret"
    SecretScrubbingFilter().filter(record)
    formatted = json.loads(JsonLogFormatter().format(record))
    assert "SecretKeyValue" not in formatted["message"]
    assert formatted["password"] == "[REDACTED]"


def test_argon2id_password_hashing_and_verification() -> None:
    hashed = hash_password("StrongPass!2026")
    assert hashed.startswith("$argon2id$")
    assert verify_password("StrongPass!2026", hashed) is True
    assert verify_password("WrongPass!2026", hashed) is False

    with pytest.raises(ValidationError):
        hash_password("short")


def test_api_key_generation_and_hmac_verification() -> None:
    pepper = "unit-test-pepper-value-with-32-plus-bytes"
    generated = generate_api_key(pepper=pepper, prefix="axm_live_")
    assert generated.raw_key.startswith("axm_live_")
    assert generated.key_prefix.startswith("axm_live_")
    assert len(generated.key_hash) == 64
    assert generated.raw_key not in generated.key_hash
    assert verify_api_key_hash(generated.raw_key, generated.key_hash, pepper) is True
    assert verify_api_key_hash(generated.raw_key + "x", generated.key_hash, pepper) is False
    assert verify_api_key_hash(generated.raw_key, generated.key_hash, "other-pepper" * 4) is False


def test_jwt_access_and_refresh_token_roundtrip() -> None:
    secret = "jwt-unit-test-secret-key-minimum-32-chars"
    access = create_access_token(
        subject="user-123",
        secret_key=secret,
        extra_claims={"is_superadmin": False},
    )
    decoded = decode_jwt_token(token=access, secret_key=secret, expected_type="access")
    assert decoded["sub"] == "user-123"
    assert decoded["type"] == "access"

    with pytest.raises(AuthenticationError):
        decode_jwt_token(token=access, secret_key=secret, expected_type="refresh")

    refresh, jti, expires_at = create_refresh_token(subject="user-123", secret_key=secret)
    decoded_refresh = decode_jwt_token(token=refresh, secret_key=secret, expected_type="refresh")
    assert decoded_refresh["jti"] == jti
    assert expires_at is not None


def test_ssrf_url_validation() -> None:
    assert validate_outbound_url("https://api.example.com/v1") == "https://api.example.com/v1"
    assert (
        validate_outbound_url("http://127.0.0.1:11434", allow_private=True)
        == "http://127.0.0.1:11434"
    )

    for blocked in (
        "http://169.254.169.254/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1/",
        "ftp://example.com/model",
        "http://user:pass@example.com",
        "http://127.0.0.1:11434",
        "http://10.0.0.5:8000",
        "http://localhost:11434",
    ):
        with pytest.raises(ValidationError):
            validate_outbound_url(blocked, allow_private=False)


async def test_health_and_readiness_endpoints(async_client: AsyncClient) -> None:
    resp = await async_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "AxiomDev"
    assert resp.headers["X-Request-ID"].startswith("req_")
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"

    v1_resp = await async_client.get("/v1/health", headers={"X-Request-ID": "custom-req-42"})
    assert v1_resp.status_code == 200
    assert v1_resp.headers["X-Request-ID"] == "custom-req-42"

    ready_resp = await async_client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"


async def test_readiness_returns_503_when_probe_fails(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)

    async def healthy_probe() -> tuple[bool, str]:
        return True, "connected"

    async def failing_probe() -> tuple[bool, str]:
        return False, "connection refused"

    app.state.readiness_probes = {"db": healthy_probe, "redis": failing_probe}
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/ready")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["checks"]["db"]["status"] == "ok"
        assert body["checks"]["redis"]["status"] == "unhealthy"


async def test_body_size_limit_and_error_handling(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)
    debug_router = APIRouter()

    @debug_router.post("/test/echo")
    async def echo(payload: dict[str, str]) -> dict[str, str]:
        return payload

    @debug_router.get("/test/rate-limit")
    async def trigger_rate_limit() -> None:
        raise RateLimitError("Too many requests", retry_after=15)

    @debug_router.get("/test/crash")
    async def trigger_crash() -> None:
        raise RuntimeError("sensitive internal db connection string")

    app.include_router(debug_router)

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        oversized = json.dumps({"data": "a" * 5000})
        resp_413 = await client.post(
            "/test/echo",
            content=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert resp_413.status_code == 413
        assert resp_413.json()["error"]["code"] == "payload_too_large"

        resp_429 = await client.get("/test/rate-limit")
        assert resp_429.status_code == 429
        assert resp_429.headers["Retry-After"] == "15"
        assert resp_429.json()["error"]["type"] == "rate_limit_error"

        resp_500 = await client.get("/test/crash")
        assert resp_500.status_code == 500
        assert "sensitive internal" not in resp_500.text
        assert resp_500.json()["error"]["code"] == "internal_server_error"
