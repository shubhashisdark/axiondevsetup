"""Shared FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings


def get_app_settings(request: Request) -> Settings:
    """Provide the active application settings bound to app.state."""
    return request.app.state.settings  # type: ignore[no-any-return]


def get_request_id(request: Request) -> str:
    """Return the correlation ID attached to the current HTTP request."""
    return str(getattr(request.state, "request_id", ""))
