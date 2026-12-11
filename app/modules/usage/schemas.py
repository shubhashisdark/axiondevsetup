"""Pydantic schemas for usage and inference request reporting."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class UsageRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    request_id: str
    user_id: UUID | None
    organization_id: UUID
    api_key_id: UUID | None
    model_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    tokens_estimated: bool
    cost_micro_usd: int
    duration_ms: float
    ttft_ms: float | None
    status: str
    error_category: str | None
    recorded_at: datetime


class ModelUsageBreakdown(BaseModel):
    model_id: str
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_micro_usd: int


class UsageSummaryResponse(BaseModel):
    organization_id: UUID
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    estimated_token_requests: int
    total_cost_micro_usd: int
    by_model: list[ModelUsageBreakdown]


class RequestLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    request_id: str
    user_id: UUID | None
    organization_id: UUID
    api_key_id: UUID | None
    model_id: str
    endpoint: str
    is_streaming: bool
    status: str
    http_status: int | None
    error_category: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    tokens_estimated: bool
    duration_ms: float | None
    ttft_ms: float | None
    created_at: datetime
    completed_at: datetime | None
