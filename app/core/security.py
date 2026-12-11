"""Cryptographic primitives: Argon2id passwords, HMAC-SHA256 API keys, JWTs, and SSRF checks."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.exceptions import AuthenticationError, ValidationError

_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

_METADATA_HOSTNAMES = frozenset(
    {
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)
_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)


@dataclass(frozen=True, slots=True)
class GeneratedApiKey:
    """Result of generating a new API key; raw_key is returned once and never stored."""

    raw_key: str
    key_prefix: str
    key_hash: str


def hash_password(plain_password: str) -> str:
    """Hash a password with Argon2id."""
    if not plain_password or len(plain_password) < 8:
        raise ValidationError("Password must be at least 8 characters long.", param="password")
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, plain_password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    """Return True if stored hash parameters should be upgraded."""
    return bool(_PASSWORD_HASHER.check_needs_rehash(password_hash))


def hash_api_key(raw_key: str, pepper: str) -> str:
    """Compute a keyed HMAC-SHA256 digest for an API key."""
    return hmac.new(
        pepper.encode("utf-8"),
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def generate_api_key(pepper: str, prefix: str = "axm_live_") -> GeneratedApiKey:
    """Generate a cryptographically random API key and its HMAC-SHA256 hash."""
    secret_body = secrets.token_urlsafe(32)
    raw_key = f"{prefix}{secret_body}"
    key_prefix = raw_key[: min(len(raw_key), len(prefix) + 8)]
    key_hash = hash_api_key(raw_key, pepper)
    return GeneratedApiKey(raw_key=raw_key, key_prefix=key_prefix, key_hash=key_hash)


def verify_api_key_hash(raw_key: str, expected_hash: str, pepper: str) -> bool:
    """Verify a raw API key against its stored HMAC-SHA256 hash in constant time."""
    computed = hash_api_key(raw_key, pepper)
    return hmac.compare_digest(computed, expected_hash)


def create_access_token(
    *,
    subject: str,
    secret_key: str,
    algorithm: str = "HS256",
    expires_minutes: int = 30,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Create a signed JWT access token."""
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "jti": str(uuid4()),
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, secret_key, algorithm=algorithm)


def create_refresh_token(
    *,
    subject: str,
    secret_key: str,
    algorithm: str = "HS256",
    expires_days: int = 14,
) -> tuple[str, str, datetime]:
    """Create a signed JWT refresh token returning (token, jti, expires_at)."""
    now = datetime.now(UTC)
    expires_at = now + timedelta(days=expires_days)
    jti = str(uuid4())
    payload = {
        "sub": subject,
        "jti": jti,
        "type": "refresh",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, secret_key, algorithm=algorithm)
    return token, jti, expires_at


def decode_jwt_token(
    *,
    token: str,
    secret_key: str,
    algorithm: str = "HS256",
    expected_type: str = "access",
) -> dict[str, Any]:
    """Validate and decode a JWT token, enforcing token type and expiration."""
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            secret_key,
            algorithms=[algorithm],
            options={"require": ["sub", "exp", "iat", "jti", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token has expired.", code="token_expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token.", code="invalid_token") from exc

    if payload.get("type") != expected_type:
        raise AuthenticationError("Invalid token type.", code="invalid_token_type")
    return payload


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
    allowed_schemes: tuple[str, ...] = ("http", "https"),
) -> str:
    """Validate an outbound provider URL to prevent SSRF attacks."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in allowed_schemes:
        raise ValidationError(
            f"Unsupported URL scheme '{parsed.scheme}'. Allowed: {', '.join(allowed_schemes)}.",
            param="base_url",
        )
    if not parsed.hostname:
        raise ValidationError("URL must include a valid hostname.", param="base_url")
    if parsed.username or parsed.password:
        raise ValidationError("Embedded credentials in URL are forbidden.", param="base_url")

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname in _METADATA_HOSTNAMES:
        raise ValidationError("Cloud metadata hosts are forbidden.", param="base_url")

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None:
        if ip in _METADATA_IPS or ip.is_link_local:
            raise ValidationError("Link-local and metadata IPs are forbidden.", param="base_url")
        if not allow_private and (
            ip.is_private
            or ip.is_loopback
            or ip.is_multicast
            or ip.is_unspecified
            or ip.is_reserved
        ):
            raise ValidationError(
                "Private or loopback provider addresses are disallowed by policy.",
                param="base_url",
            )
    elif not allow_private and (hostname == "localhost" or hostname.endswith(".local")):
        raise ValidationError(
            "Localhost provider addresses are disallowed by policy.",
            param="base_url",
        )

    return url.strip().rstrip("/")
