"""OpenAI-compatible POST /v1/chat/completions endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import AuthPrincipal, get_inference_principal
from app.core.config import Settings
from app.core.dependencies import get_app_settings, get_request_id
from app.database.session import get_db_session
from app.modules.inference.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.modules.inference.service import InferenceService

router = APIRouter(tags=["OpenAI Compatible"])


@router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    summary="Create a chat completion (streaming and non-streaming)",
)
async def create_chat_completion(
    body: ChatCompletionRequest,
    request: Request,
    principal: AuthPrincipal = Depends(get_inference_principal),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    request_id: str = Depends(get_request_id),
) -> Response:
    service = InferenceService(
        session=session,
        db_manager=request.app.state.db,
        provider_registry=request.app.state.provider_registry,
        scheduler=request.app.state.scheduler,
        rate_limiter=request.app.state.rate_limiter,
        settings=settings,
        metrics=getattr(request.app.state, "metrics", None),
    )

    if body.stream:
        stream_gen, headers = await service.prepare_chat_stream(
            body=body,
            principal=principal,
            request_id=request_id,
            http_request=request,
        )
        return StreamingResponse(
            stream_gen,
            media_type="text/event-stream",
            headers=headers,
        )

    result, headers = await service.chat_completion(
        body=body, principal=principal, request_id=request_id
    )
    return JSONResponse(content=result.model_dump(exclude_none=True), headers=headers)
