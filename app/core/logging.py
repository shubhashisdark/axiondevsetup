"""Structured JSON logging with request correlation and automatic secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
user_id_ctx: ContextVar[str | None] = ContextVar("user_id", default=None)
org_id_ctx: ContextVar[str | None] = ContextVar("org_id", default=None)

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "password",
        "password_hash",
        "api_key",
        "apikey",
        "raw_key",
        "key_hash",
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "secret",
        "jwt_secret_key",
        "api_key_pepper",
        "token",
        "access_token",
        "refresh_token",
        "metrics_auth_token",
        "private_key",
        "cookie",
        "set-cookie",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\baxm_(?:live|test)_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=\-]{8,}"),
    re.compile(r"(?i)(password\s*[=:]\s*)([^\s,;\"']+)"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([^\s,;\"']+)"),
)

_STANDARD_LOG_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
        "taskName",
    }
)


def redact_text(value: str) -> str:
    """Scrub API keys, Bearer tokens, and inline credentials from log text."""
    result = value
    result = _SECRET_PATTERNS[0].sub(REDACTED, result)
    result = _SECRET_PATTERNS[1].sub(REDACTED, result)
    result = _SECRET_PATTERNS[2].sub(rf"\1{REDACTED}", result)
    result = _SECRET_PATTERNS[3].sub(rf"\1{REDACTED}", result)
    result = _SECRET_PATTERNS[4].sub(rf"\1{REDACTED}", result)
    return result


def redact_value(value: Any, key_hint: str | None = None) -> Any:
    """Recursively scrub secrets from structured log payloads."""
    if key_hint and key_hint.lower().strip() in _SENSITIVE_KEY_NAMES:
        return REDACTED
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {str(k): redact_value(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact_value(item) for item in value]
    return value


class SecretScrubbingFilter(logging.Filter):
    """Logging filter that guarantees secrets never reach log handlers."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_value(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_value(arg) for arg in record.args)
            else:
                record.args = redact_value(record.args)
        for key in list(record.__dict__.keys()):
            if key not in _STANDARD_LOG_ATTRS:
                record.__dict__[key] = redact_value(record.__dict__[key], key_hint=key)
        return True


class JsonLogFormatter(logging.Formatter):
    """Emit structured single-line JSON log entries."""

    def format(self, record: logging.LogRecord) -> str:
        message = redact_text(record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }

        request_id = request_id_ctx.get()
        if request_id:
            payload["request_id"] = request_id
        user_id = user_id_ctx.get()
        if user_id:
            payload["user_id"] = user_id
        org_id = org_id_ctx.get()
        if org_id:
            payload["organization_id"] = org_id

        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = redact_value(value, key_hint=key)

        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure root and Uvicorn loggers for structured JSON output."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(SecretScrubbingFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        logger = logging.getLogger(logger_name)
        logger.handlers.clear()
        logger.propagate = True
        logger.setLevel(level)
