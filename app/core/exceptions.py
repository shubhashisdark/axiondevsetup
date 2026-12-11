"""Structured exception hierarchy and OpenAI-compatible error handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import request_id_ctx

logger = logging.getLogger(__name__)


class AxiomError(Exception):
    """Base application exception translated to controlled API responses."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_type: str = "server_error"
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_type is not None:
            self.error_type = error_type
        if code is not None:
            self.code = code
        self.param = param
        self.headers = headers or {}


class AuthenticationError(AxiomError):
    status_code = status.HTTP_401_UNAUTHORIZED
    error_type = "authentication_error"
    code = "invalid_authentication"


class AuthorizationError(AxiomError):
    status_code = status.HTTP_403_FORBIDDEN
    error_type = "permission_error"
    code = "insufficient_permissions"


class NotFoundError(AxiomError):
    status_code = status.HTTP_404_NOT_FOUND
    error_type = "invalid_request_error"
    code = "resource_not_found"


class ConflictError(AxiomError):
    status_code = status.HTTP_409_CONFLICT
    error_type = "invalid_request_error"
    code = "resource_conflict"


class ValidationError(AxiomError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_type = "invalid_request_error"
    code = "validation_error"


class UnsupportedParameterError(AxiomError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_type = "invalid_request_error"
    code = "unsupported_parameter"


class PayloadTooLargeError(AxiomError):
    status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    error_type = "invalid_request_error"
    code = "payload_too_large"


class RateLimitError(AxiomError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    error_type = "rate_limit_error"
    code = "rate_limit_exceeded"

    def __init__(
        self,
        message: str = "Rate limit exceeded. Please retry later.",
        *,
        retry_after: int = 60,
        headers: dict[str, str] | None = None,
    ) -> None:
        merged_headers = {"Retry-After": str(max(1, retry_after))}
        if headers:
            merged_headers.update(headers)
        super().__init__(message, headers=merged_headers)


class QuotaExceededError(AxiomError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    error_type = "insufficient_quota"
    code = "quota_exceeded"


class ModelNotFoundError(AxiomError):
    status_code = status.HTTP_404_NOT_FOUND
    error_type = "invalid_request_error"
    code = "model_not_found"


class ModelUnavailableError(AxiomError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_type = "server_error"
    code = "model_unavailable"


class ProviderUnavailableError(AxiomError):
    status_code = status.HTTP_502_BAD_GATEWAY
    error_type = "server_error"
    code = "provider_unavailable"


class ProviderTimeoutError(AxiomError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    error_type = "timeout_error"
    code = "provider_timeout"


class OverloadError(AxiomError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_type = "server_error"
    code = "server_overloaded"

    def __init__(
        self,
        message: str = "Inference capacity saturated. Please retry shortly.",
        *,
        retry_after: int = 5,
    ) -> None:
        super().__init__(message, headers={"Retry-After": str(max(1, retry_after))})


def build_error_payload(
    *,
    message: str,
    error_type: str,
    code: str | None = None,
    param: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible structured error response body."""
    payload: dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }
    if request_id:
        payload["request_id"] = request_id
    return payload


def register_exception_handlers(app: FastAPI) -> None:
    """Attach controlled JSON exception handlers that never leak internals."""

    @app.exception_handler(AxiomError)
    async def handle_axiom_error(request: Request, exc: AxiomError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
        if exc.status_code >= 500:
            logger.error(
                "Application error: %s",
                exc.message,
                extra={"error_code": exc.code, "status_code": exc.status_code},
            )
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                message=exc.message,
                error_type=exc.error_type,
                code=exc.code,
                param=exc.param,
                request_id=req_id,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
        first_error = exc.errors()[0] if exc.errors() else {}
        loc_parts = [str(p) for p in first_error.get("loc", ()) if p != "body"]
        param = ".".join(loc_parts) if loc_parts else None
        msg = first_error.get("msg", "Request validation failed.")
        detail = f"Invalid parameter '{param}': {msg}" if param else msg
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=build_error_payload(
                message=detail,
                error_type="invalid_request_error",
                code="validation_error",
                param=param,
                request_id=req_id,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
        error_type = (
            "authentication_error"
            if exc.status_code == 401
            else "permission_error"
            if exc.status_code == 403
            else "invalid_request_error"
            if 400 <= exc.status_code < 500
            else "server_error"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                message=str(exc.detail),
                error_type=error_type,
                code=f"http_{exc.status_code}",
                request_id=req_id,
            ),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None) or request_id_ctx.get()
        logger.exception("Unhandled server exception")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_payload(
                message="An internal server error occurred.",
                error_type="server_error",
                code="internal_server_error",
                request_id=req_id,
            ),
        )
