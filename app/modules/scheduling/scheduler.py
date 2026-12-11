"""Inference scheduler with per-model & per-GPU concurrency limits, priority queue, backpressure."""

from __future__ import annotations

import asyncio
import heapq
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from app.core.exceptions import OverloadError


class RequestPriority(IntEnum):
    HIGH = 0
    NORMAL = 1
    LOW = 2


@dataclass(slots=True)
class SchedulerStats:
    active_requests: int
    queued_requests: int
    max_queue_size: int
    per_model_active: dict[str, int]
    per_gpu_active: dict[str, int]


class BaseInferenceScheduler(ABC):
    """Abstract scheduler interface ready for future multi-worker/distributed backends."""

    @abstractmethod
    @asynccontextmanager
    async def acquire(
        self,
        *,
        model_id: str,
        gpu_node: str = "local-gpu-0",
        max_model_concurrency: int | None = None,
        priority: RequestPriority = RequestPriority.NORMAL,
    ) -> AsyncIterator[None]:
        """Acquire a concurrency slot for model and GPU node, applying backpressure."""
        yield  # pragma: no cover

    @abstractmethod
    def stats(self) -> SchedulerStats:
        """Return live scheduler utilization counters."""


class LocalAsyncScheduler(BaseInferenceScheduler):
    """Single-machine async inference scheduler with priority queueing and overload protection."""

    def __init__(
        self,
        *,
        max_concurrent_per_model: int = 4,
        max_concurrent_per_gpu: int = 8,
        max_queue_size: int = 100,
        queue_timeout_seconds: float = 30.0,
    ) -> None:
        self.max_concurrent_per_model = max(1, max_concurrent_per_model)
        self.max_concurrent_per_gpu = max(1, max_concurrent_per_gpu)
        self.max_queue_size = max(1, max_queue_size)
        self.queue_timeout_seconds = queue_timeout_seconds

        self._lock = asyncio.Lock()
        self._seq = 0
        self._active_total = 0
        self._per_model_active: dict[str, int] = {}
        self._per_gpu_active: dict[str, int] = {}
        # Heap entries: (priority, seq, model_id, gpu_node, model_limit, event)
        self._waiters: list[tuple[int, int, str, str, int, asyncio.Event]] = []
        self._cancelled_seqs: set[int] = set()

    def _can_grant(self, model_id: str, gpu_node: str, model_limit: int) -> bool:
        model_active = self._per_model_active.get(model_id, 0)
        gpu_active = self._per_gpu_active.get(gpu_node, 0)
        return model_active < model_limit and gpu_active < self.max_concurrent_per_gpu

    def _increment_active(self, model_id: str, gpu_node: str) -> None:
        self._active_total += 1
        self._per_model_active[model_id] = self._per_model_active.get(model_id, 0) + 1
        self._per_gpu_active[gpu_node] = self._per_gpu_active.get(gpu_node, 0) + 1

    def _decrement_active(self, model_id: str, gpu_node: str) -> None:
        self._active_total = max(0, self._active_total - 1)
        m_val = self._per_model_active.get(model_id, 1) - 1
        if m_val <= 0:
            self._per_model_active.pop(model_id, None)
        else:
            self._per_model_active[model_id] = m_val

        g_val = self._per_gpu_active.get(gpu_node, 1) - 1
        if g_val <= 0:
            self._per_gpu_active.pop(gpu_node, None)
        else:
            self._per_gpu_active[gpu_node] = g_val

    def _dispatch_waiters_locked(self) -> None:
        """Wake the highest-priority eligible waiter(s) whose model+GPU slots are available."""
        kept: list[tuple[int, int, str, str, int, asyncio.Event]] = []
        while self._waiters:
            entry = heapq.heappop(self._waiters)
            _prio, seq, model_id, gpu_node, model_limit, event = entry
            if seq in self._cancelled_seqs:
                self._cancelled_seqs.discard(seq)
                continue
            if self._can_grant(model_id, gpu_node, model_limit):
                self._increment_active(model_id, gpu_node)
                event.set()
            else:
                kept.append(entry)
        for entry in kept:
            heapq.heappush(self._waiters, entry)

    def _live_queued_count(self) -> int:
        return sum(1 for item in self._waiters if item[1] not in self._cancelled_seqs)

    @asynccontextmanager
    async def acquire(
        self,
        *,
        model_id: str,
        gpu_node: str = "local-gpu-0",
        max_model_concurrency: int | None = None,
        priority: RequestPriority = RequestPriority.NORMAL,
    ) -> AsyncIterator[None]:
        model_limit = max(1, max_model_concurrency or self.max_concurrent_per_model)
        event: asyncio.Event | None = None
        seq = -1

        async with self._lock:
            if self._can_grant(model_id, gpu_node, model_limit) and self._live_queued_count() == 0:
                self._increment_active(model_id, gpu_node)
            else:
                if self._live_queued_count() >= self.max_queue_size:
                    raise OverloadError(
                        "Inference queue is saturated. Please retry later.",
                        retry_after=5,
                    )
                self._seq += 1
                seq = self._seq
                event = asyncio.Event()
                heapq.heappush(
                    self._waiters,
                    (int(priority), seq, model_id, gpu_node, model_limit, event),
                )

        if event is not None:
            try:
                await asyncio.wait_for(event.wait(), timeout=self.queue_timeout_seconds)
            except TimeoutError as exc:
                async with self._lock:
                    if event.is_set():
                        # Granted right as timeout fired -> release cleanly
                        self._decrement_active(model_id, gpu_node)
                        self._dispatch_waiters_locked()
                    else:
                        self._cancelled_seqs.add(seq)
                raise OverloadError(
                    "Timed out waiting for available inference capacity.",
                    retry_after=5,
                ) from exc
            except asyncio.CancelledError:
                async with self._lock:
                    if event.is_set():
                        self._decrement_active(model_id, gpu_node)
                        self._dispatch_waiters_locked()
                    else:
                        self._cancelled_seqs.add(seq)
                raise

        try:
            yield
        finally:
            async with self._lock:
                self._decrement_active(model_id, gpu_node)
                self._dispatch_waiters_locked()

    def stats(self) -> SchedulerStats:
        return SchedulerStats(
            active_requests=self._active_total,
            queued_requests=self._live_queued_count(),
            max_queue_size=self.max_queue_size,
            per_model_active=dict(self._per_model_active),
            per_gpu_active=dict(self._per_gpu_active),
        )

    def stats_dict(self) -> dict[str, Any]:
        s = self.stats()
        return {
            "active_requests": s.active_requests,
            "queued_requests": s.queued_requests,
            "max_queue_size": s.max_queue_size,
            "per_model_active": s.per_model_active,
            "per_gpu_active": s.per_gpu_active,
        }
