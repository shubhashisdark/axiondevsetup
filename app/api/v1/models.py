"""OpenAI-compatible GET /v1/models and GET /v1/models/{model_id} endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import AuthPrincipal, get_inference_principal
from app.core.config import Settings
from app.core.dependencies import get_app_settings
from app.database.models.model_registry import RegisteredModel
from app.database.session import get_db_session
from app.modules.inference.schemas import OpenAIModelListResponse, OpenAIModelObject
from app.modules.models.service import ModelRegistryService

router = APIRouter(tags=["OpenAI Compatible"])


def _serialize_model(model: RegisteredModel) -> OpenAIModelObject:
    return OpenAIModelObject(
        id=model.model_id,
        created=int(model.created_at.timestamp()),
        owned_by="axiomdev",
        display_name=model.display_name,
        context_window=model.context_window,
        max_output_tokens=model.max_output_tokens,
        capabilities=model.capabilities_json or {},
        status=model.status,
    )


@router.get("/models", response_model=OpenAIModelListResponse)
async def list_models(
    request: Request,
    principal: AuthPrincipal = Depends(get_inference_principal),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> OpenAIModelListResponse:
    principal.require_scope("models:read")
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    models = await svc.list_accessible_models(organization_id=principal.organization_id)
    return OpenAIModelListResponse(data=[_serialize_model(m) for m in models])


@router.get("/models/{model_id:path}", response_model=OpenAIModelObject)
async def retrieve_model(
    model_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(get_inference_principal),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> OpenAIModelObject:
    principal.require_scope("models:read")
    svc = ModelRegistryService(session, request.app.state.provider_registry, settings)
    model = await svc.get_accessible_model(
        requested_id=model_id, organization_id=principal.organization_id
    )
    return _serialize_model(model)
