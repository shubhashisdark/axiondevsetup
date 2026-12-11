"""Billing service using exact integer minor currency units and idempotent payment confirmation."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError, ValidationError
from app.database.models.billing import (
    BillingModel,
    Credit,
    Invoice,
    InvoiceStatus,
    Payment,
    PaymentStatus,
    Plan,
    PricingRule,
    Subscription,
    SubscriptionStatus,
)
from app.database.models.usage import UsageRecord
from app.modules.audit.service import AuditService


def micro_usd_to_cents_ceil(micro_usd: int) -> int:
    """Convert micro-USD (1e-6 USD) to integer cents (1e-2 USD) without float rounding loss."""
    if micro_usd <= 0:
        return 0
    return (micro_usd + 9_999) // 10_000


class BillingService:
    """Manage plans, pricing rules, credits, subscriptions, invoices, and payment webhooks."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.audit = AuditService(session)

    async def create_plan(
        self,
        *,
        code: str,
        name: str,
        billing_model: BillingModel,
        monthly_price_cents: int = 0,
        included_tokens: int = 0,
        default_rpm: int = 60,
        default_rph: int = 1000,
        default_rpd: int = 10000,
        default_concurrent: int = 10,
        metadata_json: dict[str, Any] | None = None,
        actor_user_id: UUID | None = None,
    ) -> Plan:
        existing = (
            await self.session.execute(select(Plan).where(Plan.code == code))
        ).scalar_one_or_none()
        if existing is not None:
            raise ConflictError(f"Plan '{code}' already exists.")
        plan = Plan(
            code=code.strip().lower(),
            name=name.strip(),
            billing_model=billing_model.value,
            monthly_price_cents=monthly_price_cents,
            included_tokens=included_tokens,
            default_rpm=default_rpm,
            default_rph=default_rph,
            default_rpd=default_rpd,
            default_concurrent=default_concurrent,
            metadata_json=metadata_json or {},
        )
        self.session.add(plan)
        await self.session.flush()
        await self.audit.record(
            action="billing.plan_created",
            resource_type="plan",
            resource_id=str(plan.id),
            actor_user_id=actor_user_id,
            metadata={"code": plan.code, "monthly_price_cents": monthly_price_cents},
        )
        return plan

    async def list_plans(self) -> list[Plan]:
        stmt = select(Plan).where(Plan.is_active.is_(True)).order_by(Plan.monthly_price_cents.asc())
        return list((await self.session.execute(stmt)).scalars().all())

    async def create_pricing_rule(
        self,
        *,
        model_id: str,
        input_price_micro_usd_per_1m: int,
        output_price_micro_usd_per_1m: int,
        plan_id: UUID | None = None,
        actor_user_id: UUID | None = None,
    ) -> PricingRule:
        rule = PricingRule(
            model_id=model_id.strip(),
            plan_id=plan_id,
            input_price_micro_usd_per_1m=input_price_micro_usd_per_1m,
            output_price_micro_usd_per_1m=output_price_micro_usd_per_1m,
            is_active=True,
        )
        self.session.add(rule)
        await self.session.flush()
        await self.audit.record(
            action="billing.pricing_rule_created",
            resource_type="pricing_rule",
            resource_id=str(rule.id),
            actor_user_id=actor_user_id,
            metadata={"model_id": model_id},
        )
        return rule

    async def grant_credit(
        self,
        *,
        organization_id: UUID,
        amount_cents: int,
        reason: str,
        expires_in_days: int | None = None,
        actor_user_id: UUID | None = None,
    ) -> Credit:
        expires_at = (
            datetime.now(UTC) + timedelta(days=expires_in_days)
            if expires_in_days is not None
            else None
        )
        credit = Credit(
            organization_id=organization_id,
            amount_cents=amount_cents,
            remaining_cents=amount_cents,
            reason=reason.strip(),
            expires_at=expires_at,
            created_by_user_id=actor_user_id,
        )
        self.session.add(credit)
        await self.session.flush()
        await self.audit.record(
            action="billing.credit_granted",
            resource_type="credit",
            resource_id=str(credit.id),
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            metadata={"amount_cents": amount_cents},
        )
        return credit

    async def get_available_credit_cents(self, organization_id: UUID) -> int:
        now = datetime.now(UTC)
        stmt = select(func.coalesce(func.sum(Credit.remaining_cents), 0)).where(
            Credit.organization_id == organization_id,
            Credit.remaining_cents > 0,
            or_(Credit.expires_at.is_(None), Credit.expires_at > now),
        )
        return int((await self.session.execute(stmt)).scalar_one())

    async def create_subscription(
        self,
        *,
        organization_id: UUID,
        plan_code: str,
        actor_user_id: UUID | None = None,
    ) -> Subscription:
        """Create a subscription; paid tiers stay pending_payment until verified payment."""
        plan = (
            await self.session.execute(
                select(Plan).where(Plan.code == plan_code.strip().lower(), Plan.is_active.is_(True))
            )
        ).scalar_one_or_none()
        if plan is None:
            raise NotFoundError(f"Plan '{plan_code}' not found.")

        now = datetime.now(UTC)
        # Never activate a paid subscription before verified payment confirmation
        initial_status = (
            SubscriptionStatus.ACTIVE.value
            if plan.monthly_price_cents == 0
            else SubscriptionStatus.PENDING_PAYMENT.value
        )
        sub = Subscription(
            organization_id=organization_id,
            plan_id=plan.id,
            status=initial_status,
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
        )
        self.session.add(sub)
        await self.session.flush()
        await self.audit.record(
            action="billing.subscription_created",
            resource_type="subscription",
            resource_id=str(sub.id),
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            metadata={"plan_code": plan.code, "status": initial_status},
        )
        return sub

    async def generate_invoice_for_period(
        self,
        *,
        organization_id: UUID,
        period_start: datetime,
        period_end: datetime,
        actor_user_id: UUID | None = None,
    ) -> Invoice:
        """Compute an invoice strictly from server-recorded UsageRecord rows and active Plan."""
        if period_end <= period_start:
            raise ValidationError("period_end must be after period_start.")

        # Sum server-measured usage grouped by model
        usage_stmt = (
            select(
                UsageRecord.model_id,
                func.coalesce(func.sum(UsageRecord.input_tokens), 0),
                func.coalesce(func.sum(UsageRecord.output_tokens), 0),
                func.coalesce(func.sum(UsageRecord.cost_micro_usd), 0),
            )
            .where(
                UsageRecord.organization_id == organization_id,
                UsageRecord.recorded_at >= period_start,
                UsageRecord.recorded_at < period_end,
            )
            .group_by(UsageRecord.model_id)
        )
        rows = (await self.session.execute(usage_stmt)).all()

        line_items: list[dict[str, Any]] = []
        subtotal_cents = 0

        # Active subscription fee if present
        sub_stmt = (
            select(Subscription, Plan)
            .join(Plan, Plan.id == Subscription.plan_id)
            .where(
                Subscription.organization_id == organization_id,
                Subscription.status == SubscriptionStatus.ACTIVE.value,
            )
            .order_by(Subscription.created_at.desc())
            .limit(1)
        )
        sub_row = (await self.session.execute(sub_stmt)).first()
        sub_id: UUID | None = None
        if sub_row is not None:
            sub, plan = sub_row
            sub_id = sub.id
            if plan.monthly_price_cents > 0:
                subtotal_cents += int(plan.monthly_price_cents)
                line_items.append(
                    {
                        "type": "subscription",
                        "description": f"{plan.name} monthly subscription",
                        "amount_cents": int(plan.monthly_price_cents),
                    }
                )

        for model_id, in_toks, out_toks, cost_micro in rows:
            item_cents = micro_usd_to_cents_ceil(int(cost_micro))
            subtotal_cents += item_cents
            line_items.append(
                {
                    "type": "usage",
                    "model_id": str(model_id),
                    "input_tokens": int(in_toks),
                    "output_tokens": int(out_toks),
                    "cost_micro_usd": int(cost_micro),
                    "amount_cents": item_cents,
                }
            )

        # Apply available credits FIFO
        credit_applied = 0
        if subtotal_cents > 0:
            now = datetime.now(UTC)
            credits_stmt = (
                select(Credit)
                .where(
                    Credit.organization_id == organization_id,
                    Credit.remaining_cents > 0,
                    or_(Credit.expires_at.is_(None), Credit.expires_at > now),
                )
                .order_by(Credit.created_at.asc())
            )
            available_credits = list((await self.session.execute(credits_stmt)).scalars().all())
            remaining_due = subtotal_cents
            for credit in available_credits:
                if remaining_due <= 0:
                    break
                take = min(remaining_due, int(credit.remaining_cents))
                credit.remaining_cents -= take
                credit_applied += take
                remaining_due -= take

        total_cents = max(0, subtotal_cents - credit_applied)
        invoice_status = InvoiceStatus.PAID.value if total_cents == 0 else InvoiceStatus.OPEN.value
        invoice_num = f"INV-{datetime.now(UTC).strftime('%Y%m%d')}-{secrets.token_hex(4).upper()}"

        invoice = Invoice(
            invoice_number=invoice_num,
            organization_id=organization_id,
            subscription_id=sub_id,
            status=invoice_status,
            currency="USD",
            period_start=period_start,
            period_end=period_end,
            subtotal_cents=subtotal_cents,
            credit_applied_cents=credit_applied,
            total_cents=total_cents,
            due_at=datetime.now(UTC) + timedelta(days=14),
            paid_at=datetime.now(UTC) if total_cents == 0 else None,
            line_items_json=line_items,
        )
        self.session.add(invoice)
        await self.session.flush()
        await self.audit.record(
            action="billing.invoice_generated",
            resource_type="invoice",
            resource_id=str(invoice.id),
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            metadata={
                "invoice_number": invoice.invoice_number,
                "subtotal_cents": subtotal_cents,
                "credit_applied_cents": credit_applied,
                "total_cents": total_cents,
            },
        )
        return invoice

    async def process_payment_webhook(
        self,
        *,
        provider: str,
        provider_event_id: str,
        provider_payment_id: str,
        organization_id: UUID,
        amount_cents: int,
        currency: str,
        payment_status: PaymentStatus,
        invoice_id: UUID | None = None,
        subscription_id: UUID | None = None,
    ) -> tuple[Payment, bool]:
        """Idempotently process a verified payment webhook, activating subscriptions on success."""
        existing = (
            await self.session.execute(
                select(Payment).where(Payment.provider_event_id == provider_event_id)
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing, False

        now = datetime.now(UTC)
        payment = Payment(
            organization_id=organization_id,
            invoice_id=invoice_id,
            provider=provider,
            provider_payment_id=provider_payment_id,
            provider_event_id=provider_event_id,
            amount_cents=amount_cents,
            currency=currency.upper(),
            status=payment_status.value,
            confirmed_at=now if payment_status == PaymentStatus.SUCCEEDED else None,
        )
        self.session.add(payment)
        await self.session.flush()

        if payment_status == PaymentStatus.SUCCEEDED:
            if invoice_id is not None:
                invoice = await self.session.get(Invoice, invoice_id)
                if invoice is not None and invoice.organization_id == organization_id:
                    invoice.status = InvoiceStatus.PAID.value
                    invoice.paid_at = now
                    if subscription_id is None:
                        subscription_id = invoice.subscription_id

            if subscription_id is not None:
                sub = await self.session.get(Subscription, subscription_id)
                if sub is not None and sub.organization_id == organization_id:
                    sub.status = SubscriptionStatus.ACTIVE.value

        await self.session.flush()
        await self.audit.record(
            action="billing.payment_webhook_processed",
            resource_type="payment",
            resource_id=str(payment.id),
            organization_id=organization_id,
            metadata={
                "provider": provider,
                "provider_event_id": provider_event_id,
                "status": payment_status.value,
                "amount_cents": amount_cents,
            },
        )
        return payment, True

    async def get_organization_billing_summary(self, organization_id: UUID) -> dict[str, Any]:
        sub_stmt = (
            select(Subscription, Plan)
            .join(Plan, Plan.id == Subscription.plan_id)
            .where(Subscription.organization_id == organization_id)
            .order_by(Subscription.created_at.desc())
            .limit(1)
        )
        sub_row = (await self.session.execute(sub_stmt)).first()
        invoices = list(
            (
                await self.session.execute(
                    select(Invoice)
                    .where(Invoice.organization_id == organization_id)
                    .order_by(Invoice.created_at.desc())
                    .limit(20)
                )
            )
            .scalars()
            .all()
        )
        credit_balance = await self.get_available_credit_cents(organization_id)
        return {
            "organization_id": str(organization_id),
            "available_credit_cents": credit_balance,
            "subscription": (
                {
                    "id": str(sub_row[0].id),
                    "status": sub_row[0].status,
                    "plan_code": sub_row[1].code,
                    "plan_name": sub_row[1].name,
                    "monthly_price_cents": int(sub_row[1].monthly_price_cents),
                    "current_period_end": sub_row[0].current_period_end.isoformat(),
                }
                if sub_row is not None
                else None
            ),
            "recent_invoices": [
                {
                    "id": str(inv.id),
                    "invoice_number": inv.invoice_number,
                    "status": inv.status,
                    "subtotal_cents": int(inv.subtotal_cents),
                    "credit_applied_cents": int(inv.credit_applied_cents),
                    "total_cents": int(inv.total_cents),
                    "currency": inv.currency,
                }
                for inv in invoices
            ],
        }
