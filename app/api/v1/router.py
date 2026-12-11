"""Top-level OpenAI-compatible v1 API router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.chat import router as chat_router
from app.api.v1.completions import router as completions_router
from app.api.v1.embeddings import router as embeddings_router
from app.api.v1.health import router as health_router
from app.api.v1.models import router as models_router

v1_router = APIRouter(prefix="/v1")
v1_router.include_router(health_router)
v1_router.include_router(chat_router)
v1_router.include_router(completions_router)
v1_router.include_router(embeddings_router)
v1_router.include_router(models_router)
