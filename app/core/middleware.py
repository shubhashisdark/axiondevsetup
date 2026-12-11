"""HTTP middleware for request IDs, payload size enforcement, and security headers."""

from __future__ import annotations

import logging
import re
import time
from uuid import uuid4

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.exceptions import build_error_payload
from app.core.logging import org_id_ctx, request_id_ctx, user_id_ctx

logger = logging.getLogger("axiomdev.http")
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9_\-\.]{1,128}$")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach correlation request IDs and emit structured HTTP access logs."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming_id if _VALID_REQUEST_ID.match(incoming_id) else f"req_{uuid4().hex}"
        request.state.request_id = request_id

        req_token = request_id_ctx.set(request_id)
        user_token = user_id_ctx.set(None)
        org_token = org_id_ctx.set(None)

        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            # Access log emitted on normal return below; reset context on exit
            request_id_ctx.reset(req_token)
            user_id_ctx.reset(user_token)
            org_id_ctx.reset(org_token)

        response.headers["X-Request-ID"] = request_id
        metrics = getattr(request.app.state, "metrics", None)
        if metrics is not None and request.url.path != "/metrics":
            route = request.scope.get("route")
            path_label = getattr(route, "path", request.url.path)
            metrics.http_requests_total.labels(
                method=request.method,
                path=path_label,
                status_code=str(response.status_code),
            ).inc()
            metrics.http_request_duration_seconds.labels(
                method=request.method,
                path=path_label,
            ).observe(duration_ms / 1000.0)
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client_ip": request.client.host if request.client else None,
            },
        )
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply baseline HTTP defensive headers to every response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-XSS-Protection", "0")
        if request.url.path.startswith(("/api/v1/auth", "/api/v1/keys")):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


class BodySizeLimitMiddleware:
    """ASGI middleware enforcing a hard upper bound on request body size."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_length_raw = headers.get(b"content-length")
        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw.decode("ascii"))
            except ValueError:
                content_length = 0
            if content_length > self.max_body_bytes:
                await self._send_413(scope, receive, send)
                return

        received_bytes = 0
        body_too_large = False

        async def limited_receive() -> Message:
            nonlocal received_bytes, body_too_large
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_body_bytes:
                    body_too_large = True
                    raise _PayloadLimitExceeded()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _PayloadLimitExceeded:
            await self._send_413(scope, receive, send)

    async def _send_413(self, scope: Scope, receive: Receive, send: Send) -> None:
        message = f"Request body exceeds maximum allowed size of {self.max_body_bytes} bytes."
        response = JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content=build_error_payload(
                message=message,
                error_type="invalid_request_error",
                code="payload_too_large",
            ),
        )
        await response(scope, receive, send)


class _PayloadLimitExceeded(Exception):
    """Internal sentinel raised when streamed body exceeds max_body_bytes."""
