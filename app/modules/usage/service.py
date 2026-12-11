"""Durable server-computed usage recording and tenant-scoped analytics."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.billing import PricingRule
from app.database.models.usage import InferenceRequest, RequestStatus, UsageRecord
from app.modules.usage.schemas import ModelUsageBreakdown, UsageSummaryResponse


def calculate_cost_micro_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    input_price_micro_usd_per_1m: int,
    output_price_micro_usd_per_1m: int,
) -> int:
    """Compute exact integer cost in micro-USD without floating-point drift."""
    numerator = max(0, input_tokens) * max(0, input_price_micro_usd_per_1m) + max(
        0, output_tokens
    ) * max(0, output_price_micro_usd_per_1m)
    return numerator // 1_000_000


class UsageService:
    """Persist and query server-measured inference usage records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _lookup_pricing_rule(self, model_id: str) -> PricingRule | None:
        stmt = (
            select(PricingRule)
            .where(PricingRule.model_id == model_id, PricingRule.is_active.is_(True))
            .order_by(PricingRule.effective_from.desc())
            .limit(1)
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def record_inference_event(
        self,
        *,
        request_id: str,
        organization_id: UUID,
        user_id: UUID | None,
        project_id: UUID | None,
        api_key_id: UUID | None,
        model_id: str,
        model_pk: UUID | None,
        endpoint: str,
        is_streaming: bool,
        status: str,
        http_status: int,
        input_tokens: int,
        output_tokens: int,
        tokens_estimated: bool,
        duration_ms: float,
        ttft_ms: float | None = None,
        error_category: str | None = None,
    ) -> UsageRecord:
        """Atomically persist both InferenceRequest and UsageRecord in one transaction."""
        now = datetime.now(UTC)
        total_tokens = max(0, input_tokens) + max(0, output_tokens)

        rule = await self._lookup_pricing_rule(model_id)
        cost_micro_usd = (
            calculate_cost_micro_usd(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                input_price_micro_usd_per_1m=rule.input_price_micro_usd_per_1m,
                output_price_micro_usd_per_1m=rule.output_price_micro_usd_per_1m,
            )
            if rule is not None
            else 0
        )

        req_row = InferenceRequest(
            request_id=request_id,
            user_id=user_id,
            organization_id=organization_id,
            project_id=project_id,
            api_key_id=api_key_id,
            model_id=model_id,
            model_pk=model_pk,
            endpoint=endpoint,
            is_streaming=is_streaming,
            status=status,
            http_status=http_status,
            error_category=error_category,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            tokens_estimated=tokens_estimated,
            duration_ms=round(duration_ms, 2),
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            completed_at=now,
        )
        self.session.add(req_row)
        await self.session.flush()

        usage_row = UsageRecord(
            request_pk=req_row.id,
            request_id=request_id,
            user_id=user_id,
            organization_id=organization_id,
            project_id=project_id,
            api_key_id=api_key_id,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            tokens_estimated=tokens_estimated,
            cost_micro_usd=cost_micro_usd,
            duration_ms=round(duration_ms, 2),
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            status=status,
            error_category=error_category,
            recorded_at=now,
        )
        self.session.add(usage_row)
        await self.session.flush()
        return usage_row

    async def list_usage(
        self,
        *,
        organization_id: UUID,
        model_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[UsageRecord]:
        stmt = select(UsageRecord).where(UsageRecord.organization_id == organization_id)
        if model_id:
            stmt = stmt.where(UsageRecord.model_id == model_id)
        if since:
            stmt = stmt.where(UsageRecord.recorded_at >= since)
        if until:
            stmt = stmt.where(UsageRecord.recorded_at <= until)
        stmt = stmt.order_by(UsageRecord.recorded_at.desc()).limit(limit).offset(offset)
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_requests(
        self,
        *,
        organization_id: UUID,
        model_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[InferenceRequest]:
        stmt = select(InferenceRequest).where(InferenceRequest.organization_id == organization_id)
        if model_id:
            stmt = stmt.where(InferenceRequest.model_id == model_id)
        stmt = stmt.order_by(InferenceRequest.created_at.desc()).limit(limit).offset(offset)
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_summary(
        self,
        *,
        organization_id: UUID,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> UsageSummaryResponse:
        filters = [UsageRecord.organization_id == organization_id]
        if since:
            filters.append(UsageRecord.recorded_at >= since)
        if until:
            filters.append(UsageRecord.recorded_at <= until)

        totals_stmt = select(
            func.count(UsageRecord.id),
            func.coalesce(
                func.sum(case((UsageRecord.status == RequestStatus.COMPLETED.value, 1), else_=0)),
                0,
            ),
            func.coalesce(
                func.sum(case((UsageRecord.status != RequestStatus.COMPLETED.value, 1), else_=0)),
                0,
            ),
            func.coalesce(func.sum(UsageRecord.input_tokens), 0),
            func.coalesce(func.sum(UsageRecord.output_tokens), 0),
            func.coalesce(func.sum(UsageRecord.total_tokens), 0),
            func.coalesce(
                func.sum(case((UsageRecord.tokens_estimated.is_(True), 1), else_=0)),
                0,
            ),
            func.coalesce(func.sum(UsageRecord.cost_micro_usd), 0),
        ).where(*filters)
        totals = (await self.session.execute(totals_stmt)).one()

        by_model_stmt = (
            select(
                UsageRecord.model_id,
                func.count(UsageRecord.id),
                func.coalesce(func.sum(UsageRecord.input_tokens), 0),
                func.coalesce(func.sum(UsageRecord.output_tokens), 0),
                func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                func.coalesce(func.sum(UsageRecord.cost_micro_usd), 0),
            )
            .where(*filters)
            .group_by(UsageRecord.model_id)
            .order_by(func.sum(UsageRecord.total_tokens).desc())
        )
        by_model_rows = (await self.session.execute(by_model_stmt)).all()
        by_model = [
            ModelUsageBreakdown(
                model_id=str(row[0]),
                requests=int(row[1]),
                input_tokens=int(row[2]),
                output_tokens=int(row[3]),
                total_tokens=int(row[4]),
                cost_micro_usd=int(row[5]),
            )
            for row in by_model_rows
        ]

        return UsageSummaryResponse(
            organization_id=organization_id,
            total_requests=int(totals[0]),
            successful_requests=int(totals[1]),
            failed_requests=int(totals[2]),
            total_input_tokens=int(totals[3]),
            total_output_tokens=int(totals[4]),
            total_tokens=int(totals[5]),
            estimated_token_requests=int(totals[6]),
            total_cost_micro_usd=int(totals[7]),
            by_model=by_model,
        )
