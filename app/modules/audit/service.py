"""Audit trail service recording security and administrative events."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import redact_value, request_id_ctx
from app.database.models.operations import AuditLog


class AuditService:
    """Persist immutable, secret-scrubbed audit log records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def record(
        self,
        *,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        organization_id: UUID | None = None,
        actor_user_id: UUID | None = None,
        actor_api_key_id: UUID | None = None,
        ip_address: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditLog:
        safe_metadata = redact_value(metadata or {})
        entry = AuditLog(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            actor_api_key_id=actor_api_key_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=ip_address,
            request_id=request_id_ctx.get(),
            metadata_json=safe_metadata if isinstance(safe_metadata, dict) else {},
        )
        self.session.add(entry)
        await self.session.flush()
        return entry
