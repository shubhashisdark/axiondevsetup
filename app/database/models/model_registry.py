"""Model providers, deployments, model registry, and model alias ORM models."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, JSONType, TimestampMixin, UUIDPrimaryKeyMixin, utcnow


class ProviderType(StrEnum):
    OLLAMA = "ollama"
    VLLM = "vllm"
    OPENAI_COMPATIBLE = "openai_compatible"


class ModelStatus(StrEnum):
    REGISTERED = "registered"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    UNAVAILABLE = "unavailable"
    ERROR = "error"
    UNLOADING = "unloading"


class ModelVisibility(StrEnum):
    PUBLIC = "public"
    ORGANIZATION = "organization"
    PRIVATE = "private"


class ModelProvider(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Configured inference backend runtime (Ollama, vLLM, OpenAI-compatible)."""

    __tablename__ = "model_providers"

    name: Mapped[str] = mapped_column(String(120), unique=True, index=True, nullable=False)
    provider_type: Mapped[str] = mapped_column(String(32), nullable=False)
    base_url: Mapped[str] = mapped_column(String(512), nullable=False)
    encrypted_api_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    connect_timeout_seconds: Mapped[float] = mapped_column(Float, default=10.0, nullable=False)
    request_timeout_seconds: Mapped[float] = mapped_column(Float, default=300.0, nullable=False)
    max_retries: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    health_status: Mapped[str] = mapped_column(String(32), default="unknown", nullable=False)
    last_health_check_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    config_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)

    models: Mapped[list[RegisteredModel]] = relationship(back_populates="provider")
    deployments: Mapped[list[ModelDeployment]] = relationship(back_populates="provider")


class ModelDeployment(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Hardware/worker deployment binding for a hosted model."""

    __tablename__ = "model_deployments"

    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    provider_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_providers.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    gpu_node: Mapped[str] = mapped_column(String(128), default="local-gpu-0", nullable=False)
    max_concurrency: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    vram_required_mb: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default=ModelStatus.READY.value, nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)

    provider: Mapped[ModelProvider] = relationship(back_populates="deployments")


class RegisteredModel(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Canonical model entry in the AxiomDev model registry."""

    __tablename__ = "models"
    __table_args__ = (
        Index("ix_models_status_active", "status", "is_active"),
        Index("ix_models_visibility_org", "visibility", "organization_id"),
    )

    model_id: Mapped[str] = mapped_column(String(200), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    provider_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_providers.id", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    provider_model_id: Mapped[str] = mapped_column(String(200), nullable=False)
    version: Mapped[str] = mapped_column(String(64), default="latest", nullable=False)
    capabilities_json: Mapped[dict[str, Any]] = mapped_column(
        JSONType,
        default=lambda: {
            "chat": True,
            "completions": True,
            "embeddings": False,
            "streaming": True,
            "tools": False,
            "response_format": False,
            "seed": True,
        },
        nullable=False,
    )
    context_window: Mapped[int] = mapped_column(Integer, default=8192, nullable=False)
    max_output_tokens: Mapped[int] = mapped_column(Integer, default=4096, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default=ModelStatus.REGISTERED.value, nullable=False
    )
    visibility: Mapped[str] = mapped_column(
        String(32), default=ModelVisibility.PUBLIC.value, nullable=False
    )
    organization_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    deployment_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_deployments.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    runtime_config_json: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    hardware_requirements_json: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    pricing_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_health_check_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    provider: Mapped[ModelProvider] = relationship(back_populates="models")
    aliases: Mapped[list[ModelAlias]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class ModelAlias(UUIDPrimaryKeyMixin, Base):
    """Alias mapping customer-facing model names to canonical registered models."""

    __tablename__ = "model_aliases"

    alias: Mapped[str] = mapped_column(String(200), unique=True, index=True, nullable=False)
    model_pk: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("models.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    organization_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    model: Mapped[RegisteredModel] = relationship(back_populates="aliases")
