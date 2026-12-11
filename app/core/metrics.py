"""Prometheus metrics registry and protected /metrics exposition endpoint."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Depends, Header, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.core.config import Settings
from app.core.dependencies import get_app_settings
from app.core.exceptions import AuthenticationError


class AxiomMetrics:
    """Isolated Prometheus CollectorRegistry tracking HTTP, inference, scheduler, and GPU stats."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)

        self.http_requests_total = Counter(
            "axiomdev_http_requests_total",
            "Total HTTP requests handled by AxiomDev gateway",
            labelnames=("method", "path", "status_code"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "axiomdev_http_request_duration_seconds",
            "HTTP request latency in seconds",
            labelnames=("method", "path"),
            registry=self.registry,
        )
        self.inference_requests_total = Counter(
            "axiomdev_inference_requests_total",
            "Total inference requests by endpoint, model, and status",
            labelnames=("endpoint", "model", "status"),
            registry=self.registry,
        )
        self.inference_duration_seconds = Histogram(
            "axiomdev_inference_duration_seconds",
            "End-to-end inference duration in seconds",
            labelnames=("endpoint", "model"),
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 180.0),
            registry=self.registry,
        )
        self.inference_ttft_seconds = Histogram(
            "axiomdev_inference_ttft_seconds",
            "Time to first token in seconds for streaming inference",
            labelnames=("model",),
            buckets=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "axiomdev_tokens_total",
            "Total input and output tokens processed",
            labelnames=("model", "direction"),
            registry=self.registry,
        )
        self.scheduler_active_requests = Gauge(
            "axiomdev_scheduler_active_requests",
            "Currently executing inference requests",
            registry=self.registry,
        )
        self.scheduler_queued_requests = Gauge(
            "axiomdev_scheduler_queued_requests",
            "Currently queued inference requests awaiting capacity",
            registry=self.registry,
        )
        self.gpu_available = Gauge(
            "axiomdev_gpu_available",
            "1 if at least one NVIDIA GPU is available, else 0",
            registry=self.registry,
        )
        self.gpu_vram_used_bytes = Gauge(
            "axiomdev_gpu_vram_used_bytes",
            "Used GPU VRAM in bytes",
            labelnames=("gpu_index", "gpu_name"),
            registry=self.registry,
        )
        self.gpu_vram_total_bytes = Gauge(
            "axiomdev_gpu_vram_total_bytes",
            "Total GPU VRAM in bytes",
            labelnames=("gpu_index", "gpu_name"),
            registry=self.registry,
        )
        self.gpu_utilization_percent = Gauge(
            "axiomdev_gpu_utilization_percent",
            "GPU compute utilization percentage",
            labelnames=("gpu_index", "gpu_name"),
            registry=self.registry,
        )
        self.model_health = Gauge(
            "axiomdev_model_health",
            "Health status of registered models (1=ready, 0=unavailable)",
            labelnames=("model",),
            registry=self.registry,
        )
        self.worker_health = Gauge(
            "axiomdev_worker_health",
            "Background worker health status (1=up, 0=down)",
            registry=self.registry,
        )

    def record_inference(
        self,
        *,
        endpoint: str,
        model_id: str,
        status: str,
        duration_seconds: float,
        ttft_seconds: float | None,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        self.inference_requests_total.labels(endpoint=endpoint, model=model_id, status=status).inc()
        self.inference_duration_seconds.labels(endpoint=endpoint, model=model_id).observe(
            max(0.0, duration_seconds)
        )
        if ttft_seconds is not None:
            self.inference_ttft_seconds.labels(model=model_id).observe(max(0.0, ttft_seconds))
        if input_tokens > 0:
            self.tokens_total.labels(model=model_id, direction="input").inc(input_tokens)
        if output_tokens > 0:
            self.tokens_total.labels(model=model_id, direction="output").inc(output_tokens)

    def refresh_runtime_gauges(self, *, scheduler: Any, gpu_monitor: Any) -> None:
        stats = scheduler.stats()
        self.scheduler_active_requests.set(stats.active_requests)
        self.scheduler_queued_requests.set(stats.queued_requests)

        snapshot = gpu_monitor.get_snapshot()
        self.gpu_available.set(1 if snapshot.available else 0)
        for dev in snapshot.devices:
            labels = {"gpu_index": str(dev.index), "gpu_name": dev.name}
            self.gpu_vram_used_bytes.labels(**labels).set(dev.used_vram_mb * 1024 * 1024)
            self.gpu_vram_total_bytes.labels(**labels).set(dev.total_vram_mb * 1024 * 1024)
            self.gpu_utilization_percent.labels(**labels).set(dev.gpu_utilization_pct)


metrics_router = APIRouter(tags=["Observability"])


@metrics_router.get("/metrics", include_in_schema=False)
async def prometheus_metrics(
    request: Request,
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_app_settings),
) -> Response:
    """Protected Prometheus scrape endpoint (requires internal METRICS_AUTH_TOKEN)."""
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    if not token or not hmac.compare_digest(token, settings.metrics_auth_token):
        raise AuthenticationError(
            "Valid internal metrics token required.", code="invalid_metrics_token"
        )

    metrics: AxiomMetrics = request.app.state.metrics
    metrics.refresh_runtime_gauges(
        scheduler=request.app.state.scheduler,
        gpu_monitor=request.app.state.gpu_monitor,
    )
    payload = generate_latest(metrics.registry)
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)
