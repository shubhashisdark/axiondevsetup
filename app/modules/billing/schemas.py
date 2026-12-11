"""Pydantic schemas for billing plans, subscriptions, pricing rules, invoices, and webhooks."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.database.models.billing import BillingModel, PaymentStatus


class CreatePlanRequest(BaseModel):
    code: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_-]+$")
    name: str = Field(min_length=2, max_length=128)
    billing_model: BillingModel = BillingModel.FREE
    monthly_price_cents: int = Field(default=0, ge=0)
    included_tokens: int = Field(default=0, ge=0)
    default_rpm: int = Field(default=60, ge=1)
    default_rph: int = Field(default=1000, ge=1)
    default_rpd: int = Field(default=10000, ge=1)
    default_concurrent: int = Field(default=10, ge=1)
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class PlanResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    code: str
    name: str
    billing_model: str
    monthly_price_cents: int
    included_tokens: int
    default_rpm: int
    default_rph: int
    default_rpd: int
    default_concurrent: int
    is_active: bool


class CreatePricingRuleRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=200)
    plan_id: UUID | None = None
    input_price_micro_usd_per_1m: int = Field(ge=0)
    output_price_micro_usd_per_1m: int = Field(ge=0)


class PricingRuleResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    model_id: str
    plan_id: UUID | None
    input_price_micro_usd_per_1m: int
    output_price_micro_usd_per_1m: int
    is_active: bool
    effective_from: datetime


class CreateSubscriptionRequest(BaseModel):
    organization_id: UUID | None = None
    plan_code: str = Field(min_length=2, max_length=64)


class SubscriptionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    organization_id: UUID
    plan_id: UUID
    status: str
    current_period_start: datetime
    current_period_end: datetime
    cancel_at_period_end: bool


class GrantCreditRequest(BaseModel):
    organization_id: UUID
    amount_cents: int = Field(gt=0)
    reason: str = Field(default="Promotional credit", max_length=255)
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class GenerateInvoiceRequest(BaseModel):
    organization_id: UUID
    period_start: datetime
    period_end: datetime


class InvoiceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    invoice_number: str
    organization_id: UUID
    subscription_id: UUID | None
    status: str
    currency: str
    period_start: datetime
    period_end: datetime
    subtotal_cents: int
    credit_applied_cents: int
    total_cents: int
    paid_at: datetime | None
    line_items_json: list[dict[str, Any]]


class PaymentWebhookRequest(BaseModel):
    provider: str = Field(min_length=2, max_length=64)
    provider_event_id: str = Field(min_length=4, max_length=128)
    provider_payment_id: str = Field(min_length=4, max_length=128)
    organization_id: UUID
    invoice_id: UUID | None = None
    subscription_id: UUID | None = None
    amount_cents: int = Field(ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=8)
    status: PaymentStatus


class PaymentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    organization_id: UUID
    invoice_id: UUID | None
    provider: str
    provider_payment_id: str
    provider_event_id: str | None
    amount_cents: int
    currency: str
    status: str
    confirmed_at: datetime | None
