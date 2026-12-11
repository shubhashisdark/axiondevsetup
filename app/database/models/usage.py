"""Inference request logs, durable usage records, and quota configuration models."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, utcnow


class RequestStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RATE_LIMITED = "rate_limited"


class QuotaScopeType(StrEnum):
    ORGANIZATION = "organization"
    USER = "user"
    API_KEY = "api_key"


class InferenceRequest(UUIDPrimaryKeyMixin, Base):
    """Per-request execution audit record for inference endpoints."""

    __tablename__ = "requests"
    __table_args__ = (
        Index("ix_requests_org_created", "organization_id", "created_at"),
        Index("ix_requests_key_created", "api_key_id", "created_at"),
        Index("ix_requests_model_status", "model_id", "status"),
    )

    request_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    project_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="SET NULL"),
        nullable=True,
    )
    api_key_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("api_keys.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    model_id: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    model_pk: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("models.id", ondelete="SET NULL"),
        nullable=True,
    )
    endpoint: Mapped[str] = mapped_column(String(128), nullable=False)
    is_streaming: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default=RequestStatus.PENDING.value, nullable=False
    )
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_estimated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    ttft_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class UsageRecord(UUIDPrimaryKeyMixin, Base):
    """Durable server-computed usage record backing analytics, quotas, and billing."""

    __tablename__ = "usage_records"
    __table_args__ = (
        Index("ix_usage_org_recorded", "organization_id", "recorded_at"),
        Index("ix_usage_user_recorded", "user_id", "recorded_at"),
        Index("ix_usage_key_recorded", "api_key_id", "recorded_at"),
        Index("ix_usage_model_recorded", "model_id", "recorded_at"),
    )

    request_pk: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("requests.id", ondelete="SET NULL"),
        unique=True,
        nullable=True,
    )
    request_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    user_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="SET NULL"),
        nullable=True,
    )
    api_key_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("api_keys.id", ondelete="SET NULL"),
        nullable=True,
    )
    model_id: Mapped[str] = mapped_column(String(200), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_estimated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cost_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ttft_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


class Quota(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Rate limit and token quota configuration per organization, user, or API key."""

    __tablename__ = "quotas"
    __table_args__ = (UniqueConstraint("scope_type", "scope_id", name="uq_quota_scope"),)

    scope_type: Mapped[str] = mapped_column(String(32), nullable=False)
    scope_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), index=True, nullable=False)
    rpm_limit: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    rph_limit: Mapped[int] = mapped_column(Integer, default=1000, nullable=False)
    rpd_limit: Mapped[int] = mapped_column(Integer, default=10000, nullable=False)
    concurrent_limit: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    monthly_token_quota: Mapped[int] = mapped_column(BigInteger, default=5_000_000, nullable=False)
    max_input_tokens: Mapped[int] = mapped_column(Integer, default=32_768, nullable=False)
    max_output_tokens: Mapped[int] = mapped_column(Integer, default=4_096, nullable=False)
