"""Durable job tracking with idempotency keys, retries, exponential backoff, and dead-lettering."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.operations import BackgroundJob, JobStatus


class JobService:
    """Manage persistent background job state, retries, and dead-letter handling."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def enqueue_record(
        self,
        *,
        job_type: str,
        payload: dict[str, Any] | None = None,
        queue_name: str = "default",
        idempotency_key: str | None = None,
        max_attempts: int = 3,
    ) -> tuple[BackgroundJob, bool]:
        """Create a job record idempotently; returns (job, created)."""
        if idempotency_key:
            existing = (
                await self.session.execute(
                    select(BackgroundJob).where(BackgroundJob.idempotency_key == idempotency_key)
                )
            ).scalar_one_or_none()
            if existing is not None:
                return existing, False

        job = BackgroundJob(
            job_type=job_type,
            queue_name=queue_name,
            idempotency_key=idempotency_key,
            status=JobStatus.QUEUED.value,
            payload_json=payload or {},
            max_attempts=max(1, max_attempts),
        )
        self.session.add(job)
        await self.session.flush()
        return job, True

    async def mark_running(self, job_id: UUID) -> BackgroundJob:
        job = await self.session.get(BackgroundJob, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        job.status = JobStatus.RUNNING.value
        job.attempts += 1
        job.started_at = datetime.now(UTC)
        await self.session.flush()
        return job

    async def mark_completed(
        self, job_id: UUID, result: dict[str, Any] | None = None
    ) -> BackgroundJob:
        job = await self.session.get(BackgroundJob, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        job.status = JobStatus.COMPLETED.value
        job.result_json = result or {}
        job.error_message = None
        job.completed_at = datetime.now(UTC)
        await self.session.flush()
        return job

    async def mark_failed_or_dead_letter(self, job_id: UUID, error_message: str) -> BackgroundJob:
        """Record failure; transition to DEAD_LETTER once max_attempts is exhausted."""
        job = await self.session.get(BackgroundJob, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        job.error_message = error_message[:2000]
        if job.attempts >= job.max_attempts:
            job.status = JobStatus.DEAD_LETTER.value
            job.completed_at = datetime.now(UTC)
        else:
            job.status = JobStatus.FAILED.value
            backoff_seconds = min(300, 2 ** max(1, job.attempts))
            job.scheduled_at = datetime.now(UTC) + timedelta(seconds=backoff_seconds)
        await self.session.flush()
        return job
