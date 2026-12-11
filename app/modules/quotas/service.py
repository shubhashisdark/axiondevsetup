"""Atomic Redis rate limiter and quota enforcement with fail-closed security."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import (
    AxiomError,
    QuotaExceededError,
    RateLimitError,
    ValidationError,
)
from app.database.models.usage import Quota, QuotaScopeType

logger = logging.getLogger(__name__)

# Atomic fixed-window counter with TTL
_LUA_WINDOW_CHECK = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    ttl = tonumber(ARGV[1])
    redis.call('EXPIRE', KEYS[1], ttl)
end
return {current, ttl}
"""

# Atomic concurrent request acquire with safety TTL
_LUA_CONCURRENT_ACQUIRE = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local limit = tonumber(ARGV[1])
if current >= limit then
    return {0, current}
end
current = redis.call('INCR', KEYS[1])
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
return {1, current}
"""

# Atomic concurrent request release (floor at 0)
_LUA_CONCURRENT_RELEASE = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if current <= 1 then
    redis.call('DEL', KEYS[1])
    return 0
end
return redis.call('DECR', KEYS[1])
"""

# Atomic monthly token addition
_LUA_ADD_TOKENS = """
local total = redis.call('INCRBY', KEYS[1], tonumber(ARGV[1]))
if redis.call('TTL', KEYS[1]) < 0 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
end
return total
"""


@dataclass(frozen=True, slots=True)
class EffectiveQuota:
    rpm_limit: int
    rph_limit: int
    rpd_limit: int
    concurrent_limit: int
    monthly_token_quota: int
    max_input_tokens: int
    max_output_tokens: int


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    limit: int
    remaining: int
    reset_seconds: int

    def headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(max(1, self.reset_seconds)),
        }


class RedisRateLimiter:
    """Distributed Redis rate limiter with atomic Lua scripts and fail-closed safety."""

    def __init__(self, redis_client: Redis | None, *, fail_closed: bool = True) -> None:
        self._redis = redis_client
        self.fail_closed = fail_closed

    async def ping(self) -> tuple[bool, str]:
        if self._redis is None:
            return False, "redis_not_configured"
        try:
            await self._redis.ping()
            return True, "connected"
        except Exception as exc:  # noqa: BLE001
            return False, f"redis_unavailable:{type(exc).__name__}"

    async def _eval_script(
        self, script: str, keys: list[str], args: list[int | str]
    ) -> list[int] | int | None:
        if self._redis is None:
            if self.fail_closed:
                raise AxiomError(
                    "Rate limiting service is currently unavailable.",
                    status_code=503,
                    error_type="server_error",
                    code="rate_limiter_unavailable",
                    headers={"Retry-After": "5"},
                )
            return None
        try:
            return await self._redis.eval(script, len(keys), *keys, *args)  # type: ignore[misc]
        except ResponseError as exc:
            if "unknown command" in str(exc).lower() and "eval" in str(exc).lower():
                return await self._eval_fallback(script, keys, args)
            logger.error("Redis rate limiter script error: %s", type(exc).__name__)
            if self.fail_closed:
                raise AxiomError(
                    "Rate limiting service is temporarily unavailable.",
                    status_code=503,
                    error_type="server_error",
                    code="rate_limiter_unavailable",
                    headers={"Retry-After": "5"},
                ) from exc
            return None
        except RedisError as exc:
            logger.error("Redis rate limiter error: %s", type(exc).__name__)
            if self.fail_closed:
                raise AxiomError(
                    "Rate limiting service is temporarily unavailable.",
                    status_code=503,
                    error_type="server_error",
                    code="rate_limiter_unavailable",
                    headers={"Retry-After": "5"},
                ) from exc
            return None

    async def _eval_fallback(
        self, script: str, keys: list[str], args: list[int | str]
    ) -> list[int] | int:
        """Transactional fallback when running against an embedded test Redis without Lua."""
        assert self._redis is not None
        key = keys[0]
        if script is _LUA_WINDOW_CHECK:
            ttl_sec = int(args[0])
            current = int(await self._redis.incr(key))
            if current == 1:
                await self._redis.expire(key, ttl_sec)
            ttl = int(await self._redis.ttl(key))
            if ttl < 0:
                await self._redis.expire(key, ttl_sec)
                ttl = ttl_sec
            return [current, ttl]
        if script is _LUA_CONCURRENT_ACQUIRE:
            limit = int(args[0])
            lease_ttl = int(args[1])
            raw = await self._redis.get(key)
            current = int(raw) if raw is not None else 0
            if current >= limit:
                return [0, current]
            new_val = int(await self._redis.incr(key))
            await self._redis.expire(key, lease_ttl)
            return [1, new_val]
        if script is _LUA_CONCURRENT_RELEASE:
            raw = await self._redis.get(key)
            current = int(raw) if raw is not None else 0
            if current <= 1:
                await self._redis.delete(key)
                return 0
            return int(await self._redis.decr(key))
        if script is _LUA_ADD_TOKENS:
            tokens = int(args[0])
            ttl_sec = int(args[1])
            total = int(await self._redis.incrby(key, tokens))
            if int(await self._redis.ttl(key)) < 0:
                await self._redis.expire(key, ttl_sec)
            return total
        raise RuntimeError("Unknown rate-limiter script")

    async def check_and_increment_windows(
        self,
        *,
        scope_key: str,
        quota: EffectiveQuota,
    ) -> RateLimitDecision:
        """Enforce RPM, RPH, and RPD limits atomically for a scope key."""
        windows = (
            ("rpm", 60, quota.rpm_limit),
            ("rph", 3600, quota.rph_limit),
            ("rpd", 86400, quota.rpd_limit),
        )
        rpm_decision = RateLimitDecision(
            limit=quota.rpm_limit, remaining=quota.rpm_limit, reset_seconds=60
        )

        for label, ttl_sec, limit in windows:
            redis_key = f"axm:rl:{scope_key}:{label}"
            result = await self._eval_script(_LUA_WINDOW_CHECK, [redis_key], [ttl_sec])
            if result is None:
                continue
            current, ttl = int(result[0]), int(result[1])  # type: ignore[index]
            if label == "rpm":
                rpm_decision = RateLimitDecision(
                    limit=limit,
                    remaining=max(0, limit - current),
                    reset_seconds=ttl,
                )
            if current > limit:
                raise RateLimitError(
                    f"Rate limit exceeded ({label.upper()}: {limit} requests).",
                    retry_after=max(1, ttl),
                    headers={
                        "X-RateLimit-Limit": str(limit),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset": str(max(1, ttl)),
                    },
                )
        return rpm_decision

    async def acquire_concurrent(
        self, *, scope_key: str, limit: int, lease_ttl_seconds: int = 360
    ) -> bool:
        """Acquire a distributed concurrent-request slot."""
        redis_key = f"axm:conc:{scope_key}"
        result = await self._eval_script(
            _LUA_CONCURRENT_ACQUIRE, [redis_key], [limit, lease_ttl_seconds]
        )
        if result is None:
            return False
        granted = int(result[0])  # type: ignore[index]
        if granted != 1:
            raise RateLimitError(
                f"Maximum concurrent requests limit ({limit}) reached.",
                retry_after=3,
            )
        return True

    async def release_concurrent(self, *, scope_key: str) -> None:
        if self._redis is None:
            return
        try:
            await self._eval_script(_LUA_CONCURRENT_RELEASE, [f"axm:conc:{scope_key}"], [])
        except (RedisError, AxiomError):
            logger.warning("Failed to release concurrent counter for %s", scope_key)

    async def check_monthly_token_quota(
        self, *, scope_key: str, monthly_limit: int, estimated_input_tokens: int = 0
    ) -> int:
        """Verify monthly token quota has not been exhausted."""
        month_bucket = datetime.now(UTC).strftime("%Y-%m")
        redis_key = f"axm:tokens:{scope_key}:{month_bucket}"
        if self._redis is None:
            if self.fail_closed:
                raise AxiomError(
                    "Quota service is currently unavailable.",
                    status_code=503,
                    error_type="server_error",
                    code="quota_service_unavailable",
                )
            return 0
        try:
            raw = await self._redis.get(redis_key)
        except RedisError as exc:
            if self.fail_closed:
                raise AxiomError(
                    "Quota service is temporarily unavailable.",
                    status_code=503,
                    error_type="server_error",
                    code="quota_service_unavailable",
                ) from exc
            return 0

        used = int(raw) if raw is not None else 0
        if used + estimated_input_tokens > monthly_limit:
            raise QuotaExceededError(f"Monthly token quota ({monthly_limit:,} tokens) exceeded.")
        return used

    async def record_tokens_used(self, *, scope_key: str, tokens: int) -> None:
        """Increment monthly token counter atomically (35-day TTL)."""
        if tokens <= 0 or self._redis is None:
            return
        month_bucket = datetime.now(UTC).strftime("%Y-%m")
        redis_key = f"axm:tokens:{scope_key}:{month_bucket}"
        try:
            await self._eval_script(_LUA_ADD_TOKENS, [redis_key], [tokens, 35 * 86400])
        except (RedisError, AxiomError):
            logger.warning("Failed to increment Redis token counter for %s", scope_key)


class QuotaService:
    """Resolve and validate effective rate limits and token quotas per tenant/user/key."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    async def resolve_effective_quota(
        self,
        *,
        organization_id: UUID,
        user_id: UUID | None = None,
        api_key_id: UUID | None = None,
        api_key_rpm_override: int | None = None,
        api_key_monthly_tokens_override: int | None = None,
    ) -> EffectiveQuota:
        rpm = self.settings.default_rpm_limit
        rph = self.settings.default_rph_limit
        rpd = self.settings.default_rpd_limit
        concurrent = self.settings.default_concurrent_requests_limit
        monthly = self.settings.default_monthly_token_quota
        max_in = self.settings.default_max_input_tokens
        max_out = self.settings.default_max_output_tokens

        scope_lookups: list[tuple[str, UUID]] = [
            (QuotaScopeType.ORGANIZATION.value, organization_id),
        ]
        if user_id is not None:
            scope_lookups.append((QuotaScopeType.USER.value, user_id))
        if api_key_id is not None:
            scope_lookups.append((QuotaScopeType.API_KEY.value, api_key_id))

        for scope_type, scope_id in scope_lookups:
            rec = (
                await self.session.execute(
                    select(Quota).where(Quota.scope_type == scope_type, Quota.scope_id == scope_id)
                )
            ).scalar_one_or_none()
            if rec is not None:
                rpm = rec.rpm_limit
                rph = rec.rph_limit
                rpd = rec.rpd_limit
                concurrent = rec.concurrent_limit
                monthly = rec.monthly_token_quota
                max_in = rec.max_input_tokens
                max_out = rec.max_output_tokens

        if api_key_rpm_override is not None:
            rpm = min(rpm, api_key_rpm_override)
        if api_key_monthly_tokens_override is not None:
            monthly = min(monthly, api_key_monthly_tokens_override)

        return EffectiveQuota(
            rpm_limit=rpm,
            rph_limit=rph,
            rpd_limit=rpd,
            concurrent_limit=concurrent,
            monthly_token_quota=monthly,
            max_input_tokens=max_in,
            max_output_tokens=max_out,
        )

    @staticmethod
    def validate_token_bounds(
        *,
        quota: EffectiveQuota,
        estimated_input_tokens: int,
        requested_max_tokens: int | None,
    ) -> None:
        if estimated_input_tokens > quota.max_input_tokens:
            raise ValidationError(
                f"Estimated input length ({estimated_input_tokens} tokens) exceeds limit "
                f"({quota.max_input_tokens} tokens).",
                param="messages",
            )
        if requested_max_tokens is not None and requested_max_tokens > quota.max_output_tokens:
            raise ValidationError(
                f"Requested max_tokens ({requested_max_tokens}) exceeds allowed output limit "
                f"({quota.max_output_tokens}).",
                param="max_tokens",
            )
