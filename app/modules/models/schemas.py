"""Pydantic schemas for model providers, registered models, aliases, and deployments."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.database.models.model_registry import ModelStatus, ModelVisibility, ProviderType


class CreateProviderRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    provider_type: ProviderType
    base_url: str = Field(min_length=8, max_length=512)
    api_key: str | None = None
    is_enabled: bool = True
    connect_timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    request_timeout_seconds: float = Field(default=300.0, gt=0.0, le=3600.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    config_json: dict[str, Any] = Field(default_factory=dict)


class ProviderAdminResponse(BaseModel):
    """Admin-only view of a model provider (never exposed to API customers)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    provider_type: str
    base_url: str
    is_enabled: bool
    health_status: str
    last_health_check_at: datetime | None
    created_at: datetime


class CreateModelRequest(BaseModel):
    model_id: str = Field(min_length=2, max_length=200)
    display_name: str = Field(min_length=2, max_length=200)
    provider_id: UUID
    provider_model_id: str = Field(min_length=1, max_length=200)
    version: str = Field(default="latest", max_length=64)
    capabilities: dict[str, Any] = Field(
        default_factory=lambda: {
            "chat": True,
            "completions": True,
            "embeddings": False,
            "streaming": True,
            "tools": True,
            "response_format": True,
            "seed": True,
        }
    )
    context_window: int = Field(default=8192, ge=128)
    max_output_tokens: int = Field(default=4096, ge=1)
    status: ModelStatus = ModelStatus.READY
    visibility: ModelVisibility = ModelVisibility.PUBLIC
    organization_id: UUID | None = None
    deployment_id: UUID | None = None
    runtime_config: dict[str, Any] = Field(default_factory=dict)
    hardware_requirements: dict[str, Any] = Field(default_factory=dict)
    pricing_metadata: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = True


class UpdateModelRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=2, max_length=200)
    version: str | None = Field(default=None, max_length=64)
    capabilities: dict[str, Any] | None = None
    context_window: int | None = Field(default=None, ge=128)
    max_output_tokens: int | None = Field(default=None, ge=1)
    status: ModelStatus | None = None
    visibility: ModelVisibility | None = None
    is_active: bool | None = None
    runtime_config: dict[str, Any] | None = None
    pricing_metadata: dict[str, Any] | None = None


class CreateModelAliasRequest(BaseModel):
    alias: str = Field(min_length=2, max_length=200)
    organization_id: UUID | None = None


class RegisteredModelResponse(BaseModel):
    """Sanitized model metadata (no internal provider URLs)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: str
    display_name: str
    provider_id: UUID
    provider_model_id: str
    version: str
    capabilities_json: dict[str, Any]
    context_window: int
    max_output_tokens: int
    status: str
    visibility: str
    organization_id: UUID | None
    deployment_id: UUID | None
    is_active: bool
    last_health_check_at: datetime | None
    created_at: datetime
    aliases: list[str] = Field(default_factory=list)
