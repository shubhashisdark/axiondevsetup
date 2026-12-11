"""Pydantic schemas for API key management and usage statistics."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class CreateApiKeyRequest(BaseModel):
    name: str = Field(min_length=2, max_length=128)
    organization_id: UUID | None = None
    project_id: UUID | None = None
    scopes: list[str] = Field(
        default_factory=lambda: [
            "inference:chat",
            "inference:completions",
            "inference:embeddings",
            "models:read",
        ]
    )
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)
    rate_limit_rpm: int | None = Field(default=None, ge=1, le=100_000)
    monthly_token_quota: int | None = Field(default=None, ge=1)
    environment: str = Field(default="live", pattern=r"^(live|test)$")


class ApiKeySummary(BaseModel):
    id: UUID
    name: str
    key_prefix: str
    organization_id: UUID
    project_id: UUID | None
    user_id: UUID
    scopes: list[str]
    is_active: bool
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    rate_limit_rpm: int | None
    monthly_token_quota: int | None
    created_at: datetime


class CreateApiKeyResponse(ApiKeySummary):
    """Returned ONCE upon creation; contains the raw secret key."""

    api_key: str


class ApiKeyUsageStatsResponse(BaseModel):
    api_key_id: UUID
    organization_id: UUID
    total_requests: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_micro_usd: int
    last_used_at: datetime | None
