"""Billing-ready platform and admin endpoints (/api/v1/billing/*)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import get_current_superadmin, get_current_user
from app.core.exceptions import ValidationError
from app.database.models.auth import User
from app.database.session import get_db_session
from app.modules.billing.schemas import (
    CreatePlanRequest,
    CreatePricingRuleRequest,
    CreateSubscriptionRequest,
    GenerateInvoiceRequest,
    GrantCreditRequest,
    InvoiceResponse,
    PaymentResponse,
    PaymentWebhookRequest,
    PlanResponse,
    PricingRuleResponse,
    SubscriptionResponse,
)
from app.modules.billing.service import BillingService
from app.modules.organizations.rbac import OrgPermission
from app.modules.organizations.service import OrganizationService

router = APIRouter(prefix="/billing", tags=["Billing"])


async def _resolve_org(
    session: AsyncSession, user: User, org_id: UUID | None, perm: OrgPermission
) -> UUID:
    org_svc = OrganizationService(session)
    if org_id is None:
        orgs = await org_svc.list_user_organizations(user)
        if not orgs:
            raise ValidationError("User does not belong to any organization.")
        org_id = orgs[0].id
    await org_svc.authorize(organization_id=org_id, user=user, permission=perm)
    return org_id


@router.get("/plans", response_model=list[PlanResponse])
async def list_plans(
    session: AsyncSession = Depends(get_db_session),
) -> list[PlanResponse]:
    plans = await BillingService(session).list_plans()
    return [PlanResponse.model_validate(p) for p in plans]


@router.get("/summary")
async def get_billing_summary(
    organization_id: UUID | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    org_id = await _resolve_org(session, current_user, organization_id, OrgPermission.BILLING_READ)
    return await BillingService(session).get_organization_billing_summary(org_id)


@router.post(
    "/subscriptions",
    response_model=SubscriptionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_subscription(
    body: CreateSubscriptionRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SubscriptionResponse:
    org_id = await _resolve_org(
        session, current_user, body.organization_id, OrgPermission.BILLING_MANAGE
    )
    sub = await BillingService(session).create_subscription(
        organization_id=org_id, plan_code=body.plan_code, actor_user_id=current_user.id
    )
    return SubscriptionResponse.model_validate(sub)


@router.post(
    "/admin/plans",
    response_model=PlanResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_plan(
    body: CreatePlanRequest,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
) -> PlanResponse:
    plan = await BillingService(session).create_plan(
        code=body.code,
        name=body.name,
        billing_model=body.billing_model,
        monthly_price_cents=body.monthly_price_cents,
        included_tokens=body.included_tokens,
        default_rpm=body.default_rpm,
        default_rph=body.default_rph,
        default_rpd=body.default_rpd,
        default_concurrent=body.default_concurrent,
        metadata_json=body.metadata_json,
        actor_user_id=admin.id,
    )
    return PlanResponse.model_validate(plan)


@router.post(
    "/admin/pricing-rules",
    response_model=PricingRuleResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_pricing_rule(
    body: CreatePricingRuleRequest,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
) -> PricingRuleResponse:
    rule = await BillingService(session).create_pricing_rule(
        model_id=body.model_id,
        plan_id=body.plan_id,
        input_price_micro_usd_per_1m=body.input_price_micro_usd_per_1m,
        output_price_micro_usd_per_1m=body.output_price_micro_usd_per_1m,
        actor_user_id=admin.id,
    )
    return PricingRuleResponse.model_validate(rule)


@router.post("/admin/credits", status_code=status.HTTP_201_CREATED)
async def grant_credit(
    body: GrantCreditRequest,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    credit = await BillingService(session).grant_credit(
        organization_id=body.organization_id,
        amount_cents=body.amount_cents,
        reason=body.reason,
        expires_in_days=body.expires_in_days,
        actor_user_id=admin.id,
    )
    return {
        "id": str(credit.id),
        "organization_id": str(credit.organization_id),
        "amount_cents": int(credit.amount_cents),
        "remaining_cents": int(credit.remaining_cents),
    }


@router.post(
    "/admin/invoices/generate",
    response_model=InvoiceResponse,
    status_code=status.HTTP_201_CREATED,
)
async def generate_invoice(
    body: GenerateInvoiceRequest,
    admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
) -> InvoiceResponse:
    invoice = await BillingService(session).generate_invoice_for_period(
        organization_id=body.organization_id,
        period_start=body.period_start,
        period_end=body.period_end,
        actor_user_id=admin.id,
    )
    return InvoiceResponse.model_validate(invoice)


@router.post("/admin/webhooks/payment", response_model=PaymentResponse)
async def ingest_verified_payment_event(
    body: PaymentWebhookRequest,
    _admin: User = Depends(get_current_superadmin),
    session: AsyncSession = Depends(get_db_session),
) -> PaymentResponse:
    """Idempotent verified payment confirmation hook (admin/payment-gateway authenticated)."""
    payment, _created = await BillingService(session).process_payment_webhook(
        provider=body.provider,
        provider_event_id=body.provider_event_id,
        provider_payment_id=body.provider_payment_id,
        organization_id=body.organization_id,
        invoice_id=body.invoice_id,
        subscription_id=body.subscription_id,
        amount_cents=body.amount_cents,
        currency=body.currency,
        payment_status=body.status,
    )
    return PaymentResponse.model_validate(payment)
