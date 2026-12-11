"""Model registry service: provider registration, discovery, aliases, health, and routing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    ModelNotFoundError,
    ModelUnavailableError,
    NotFoundError,
)
from app.core.security import validate_outbound_url
from app.database.models.model_registry import (
    ModelAlias,
    ModelDeployment,
    ModelProvider,
    ModelStatus,
    ModelVisibility,
    RegisteredModel,
)
from app.modules.audit.service import AuditService
from app.modules.providers.base import BaseInferenceProvider
from app.modules.providers.registry import ProviderRegistry
from app.modules.providers.schemas import ProviderConfig


@dataclass(frozen=True, slots=True)
class ResolvedModelRoute:
    """Resolved model, provider backend, and deployment scheduling metadata."""

    model: RegisteredModel
    provider_record: ModelProvider
    provider_client: BaseInferenceProvider
    gpu_node: str
    max_model_concurrency: int


class ModelRegistryService:
    """Manage providers, registered models, aliases, discovery, health, and routing."""

    def __init__(
        self,
        session: AsyncSession,
        provider_registry: ProviderRegistry,
        settings: Settings,
    ) -> None:
        self.session = session
        self.provider_registry = provider_registry
        self.settings = settings
        self.audit = AuditService(session)

    def _ensure_provider_client(self, record: ModelProvider) -> BaseInferenceProvider:
        if self.provider_registry.has(record.name):
            return self.provider_registry.get(record.name)
        config = ProviderConfig(
            name=record.name,
            provider_type=record.provider_type,
            base_url=record.base_url,
            api_key=record.encrypted_api_key,
            connect_timeout_seconds=record.connect_timeout_seconds,
            request_timeout_seconds=record.request_timeout_seconds,
            max_retries=record.max_retries,
            allow_private_urls=self.settings.allow_private_provider_urls,
            extra=record.config_json or {},
        )
        return self.provider_registry.register_from_config(config)

    async def register_provider(
        self,
        *,
        name: str,
        provider_type: str,
        base_url: str,
        api_key: str | None = None,
        is_enabled: bool = True,
        connect_timeout_seconds: float = 10.0,
        request_timeout_seconds: float = 300.0,
        max_retries: int = 2,
        config_json: dict | None = None,
        actor_user_id: UUID | None = None,
    ) -> ModelProvider:
        clean_url = validate_outbound_url(
            base_url, allow_private=self.settings.allow_private_provider_urls
        )
        existing = (
            await self.session.execute(select(ModelProvider).where(ModelProvider.name == name))
        ).scalar_one_or_none()
        if existing is not None:
            raise ConflictError(f"Provider '{name}' is already registered.")

        provider = ModelProvider(
            name=name.strip(),
            provider_type=provider_type,
            base_url=clean_url,
            encrypted_api_key=api_key,
            is_enabled=is_enabled,
            connect_timeout_seconds=connect_timeout_seconds,
            request_timeout_seconds=request_timeout_seconds,
            max_retries=max_retries,
            config_json=config_json or {},
        )
        self.session.add(provider)
        await self.session.flush()
        self._ensure_provider_client(provider)

        await self.audit.record(
            action="provider.registered",
            resource_type="model_provider",
            resource_id=str(provider.id),
            actor_user_id=actor_user_id,
            metadata={"name": provider.name, "provider_type": provider.provider_type},
        )
        return provider

    async def list_providers(self) -> list[ModelProvider]:
        stmt = select(ModelProvider).order_by(ModelProvider.created_at.asc())
        return list((await self.session.execute(stmt)).scalars().all())

    async def discover_provider_models(
        self, provider_id: UUID, *, actor_user_id: UUID | None = None
    ) -> list[RegisteredModel]:
        provider_record = await self.session.get(ModelProvider, provider_id)
        if provider_record is None:
            raise NotFoundError("Model provider not found.")
        client = self._ensure_provider_client(provider_record)
        discovered = await client.list_models()
        now = datetime.now(UTC)

        provider_record.health_status = "healthy"
        provider_record.last_health_check_at = now

        synced: list[RegisteredModel] = []
        for info in discovered:
            existing = (
                await self.session.execute(
                    select(RegisteredModel)
                    .options(selectinload(RegisteredModel.aliases))
                    .where(RegisteredModel.model_id == info.id)
                )
            ).scalar_one_or_none()
            if existing is None:
                model = RegisteredModel(
                    model_id=info.id,
                    display_name=info.name,
                    provider_id=provider_record.id,
                    provider_model_id=info.id,
                    context_window=info.context_window or 8192,
                    status=ModelStatus.READY.value,
                    visibility=ModelVisibility.PUBLIC.value,
                    is_active=True,
                    last_health_check_at=now,
                )
                self.session.add(model)
                await self.session.flush()
                synced.append(model)
            else:
                existing.status = ModelStatus.READY.value
                existing.last_health_check_at = now
                if info.context_window:
                    existing.context_window = info.context_window
                synced.append(existing)

        await self.session.flush()
        await self.audit.record(
            action="provider.models_discovered",
            resource_type="model_provider",
            resource_id=str(provider_record.id),
            actor_user_id=actor_user_id,
            metadata={"discovered_count": len(synced)},
        )
        return synced

    async def register_model(
        self,
        *,
        model_id: str,
        display_name: str,
        provider_id: UUID,
        provider_model_id: str,
        version: str = "latest",
        capabilities: dict | None = None,
        context_window: int = 8192,
        max_output_tokens: int = 4096,
        status: str = ModelStatus.READY.value,
        visibility: str = ModelVisibility.PUBLIC.value,
        organization_id: UUID | None = None,
        deployment_id: UUID | None = None,
        runtime_config: dict | None = None,
        hardware_requirements: dict | None = None,
        pricing_metadata: dict | None = None,
        is_active: bool = True,
        actor_user_id: UUID | None = None,
    ) -> RegisteredModel:
        provider = await self.session.get(ModelProvider, provider_id)
        if provider is None:
            raise NotFoundError("Model provider not found.")
        dup = (
            await self.session.execute(
                select(RegisteredModel).where(RegisteredModel.model_id == model_id)
            )
        ).scalar_one_or_none()
        if dup is not None:
            raise ConflictError(f"Model '{model_id}' is already registered.")

        model = RegisteredModel(
            model_id=model_id.strip(),
            display_name=display_name.strip(),
            provider_id=provider_id,
            provider_model_id=provider_model_id.strip(),
            version=version,
            capabilities_json=capabilities
            or {
                "chat": True,
                "completions": True,
                "embeddings": False,
                "streaming": True,
                "tools": True,
                "response_format": True,
                "seed": True,
            },
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            status=status,
            visibility=visibility,
            organization_id=organization_id,
            deployment_id=deployment_id,
            runtime_config_json=runtime_config or {},
            hardware_requirements_json=hardware_requirements or {},
            pricing_metadata_json=pricing_metadata or {},
            is_active=is_active,
        )
        self.session.add(model)
        await self.session.flush()
        await self.audit.record(
            action="model.registered",
            resource_type="model",
            resource_id=str(model.id),
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            metadata={"model_id": model.model_id},
        )
        return model

    async def update_model(
        self,
        model_pk: UUID,
        *,
        updates: dict,
        actor_user_id: UUID | None = None,
    ) -> RegisteredModel:
        model = (
            await self.session.execute(
                select(RegisteredModel)
                .options(selectinload(RegisteredModel.aliases))
                .where(RegisteredModel.id == model_pk)
            )
        ).scalar_one_or_none()
        if model is None:
            raise ModelNotFoundError("Registered model not found.")

        field_map = {
            "display_name": "display_name",
            "version": "version",
            "capabilities": "capabilities_json",
            "context_window": "context_window",
            "max_output_tokens": "max_output_tokens",
            "status": "status",
            "visibility": "visibility",
            "is_active": "is_active",
            "runtime_config": "runtime_config_json",
            "pricing_metadata": "pricing_metadata_json",
        }
        for key, value in updates.items():
            if value is not None and key in field_map:
                setattr(model, field_map[key], value.value if hasattr(value, "value") else value)
        await self.session.flush()
        await self.audit.record(
            action="model.updated",
            resource_type="model",
            resource_id=str(model.id),
            actor_user_id=actor_user_id,
            metadata={"model_id": model.model_id, "fields": list(updates.keys())},
        )
        return model

    async def create_alias(
        self,
        *,
        model_pk: UUID,
        alias: str,
        organization_id: UUID | None = None,
        actor_user_id: UUID | None = None,
    ) -> ModelAlias:
        model = await self.session.get(RegisteredModel, model_pk)
        if model is None:
            raise ModelNotFoundError("Registered model not found.")
        dup = (
            await self.session.execute(select(ModelAlias).where(ModelAlias.alias == alias))
        ).scalar_one_or_none()
        if dup is not None:
            raise ConflictError(f"Model alias '{alias}' already exists.")
        record = ModelAlias(
            alias=alias.strip(),
            model_pk=model.id,
            organization_id=organization_id,
        )
        self.session.add(record)
        await self.session.flush()
        await self.audit.record(
            action="model.alias_created",
            resource_type="model_alias",
            resource_id=str(record.id),
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            metadata={"alias": alias, "model_id": model.model_id},
        )
        return record

    async def check_model_health(self, model_pk: UUID) -> dict[str, object]:
        model = (
            await self.session.execute(
                select(RegisteredModel)
                .options(selectinload(RegisteredModel.provider))
                .where(RegisteredModel.id == model_pk)
            )
        ).scalar_one_or_none()
        if model is None:
            raise ModelNotFoundError("Registered model not found.")
        client = self._ensure_provider_client(model.provider)
        health = await client.health_check()
        now = datetime.now(UTC)
        model.last_health_check_at = now
        model.status = ModelStatus.READY.value if health.healthy else ModelStatus.UNAVAILABLE.value
        model.provider.health_status = "healthy" if health.healthy else "unhealthy"
        model.provider.last_health_check_at = now
        await self.session.flush()
        return {
            "model_id": model.model_id,
            "status": model.status,
            "healthy": health.healthy,
            "latency_ms": health.latency_ms,
            "detail": health.detail,
        }

    async def list_accessible_models(
        self, *, organization_id: UUID, include_inactive: bool = False
    ) -> list[RegisteredModel]:
        """List models visible to a tenant organization."""
        stmt = (
            select(RegisteredModel)
            .options(selectinload(RegisteredModel.aliases))
            .where(
                or_(
                    RegisteredModel.visibility == ModelVisibility.PUBLIC.value,
                    RegisteredModel.organization_id == organization_id,
                )
            )
            .order_by(RegisteredModel.model_id.asc())
        )
        if not include_inactive:
            stmt = stmt.where(
                RegisteredModel.is_active.is_(True),
                RegisteredModel.status == ModelStatus.READY.value,
            )
        return list((await self.session.execute(stmt)).scalars().all())

    async def get_accessible_model(
        self, *, requested_id: str, organization_id: UUID
    ) -> RegisteredModel:
        """Resolve a canonical model_id or alias with tenant visibility check."""
        stmt = (
            select(RegisteredModel)
            .options(
                selectinload(RegisteredModel.provider),
                selectinload(RegisteredModel.aliases),
            )
            .where(RegisteredModel.model_id == requested_id)
        )
        model = (await self.session.execute(stmt)).scalar_one_or_none()

        if model is None:
            alias_stmt = select(ModelAlias).where(
                ModelAlias.alias == requested_id,
                or_(
                    ModelAlias.organization_id.is_(None),
                    ModelAlias.organization_id == organization_id,
                ),
            )
            alias_rec = (await self.session.execute(alias_stmt)).scalar_one_or_none()
            if alias_rec is not None:
                model = (
                    await self.session.execute(
                        select(RegisteredModel)
                        .options(
                            selectinload(RegisteredModel.provider),
                            selectinload(RegisteredModel.aliases),
                        )
                        .where(RegisteredModel.id == alias_rec.model_pk)
                    )
                ).scalar_one_or_none()

        if model is None:
            raise ModelNotFoundError(f"Model '{requested_id}' does not exist.")
        if (
            model.visibility != ModelVisibility.PUBLIC.value
            and model.organization_id != organization_id
        ):
            raise ModelNotFoundError(f"Model '{requested_id}' does not exist.")
        return model

    async def resolve_model_for_inference(
        self, *, requested_id: str, organization_id: UUID
    ) -> ResolvedModelRoute:
        """Resolve a ready, active model and its concrete inference provider client."""
        model = await self.get_accessible_model(
            requested_id=requested_id, organization_id=organization_id
        )
        if not model.is_active or model.status != ModelStatus.READY.value:
            raise ModelUnavailableError(
                f"Model '{model.model_id}' is currently unavailable (status={model.status})."
            )
        if not model.provider.is_enabled:
            raise ModelUnavailableError(f"Model '{model.model_id}' runtime is currently disabled.")

        client = self._ensure_provider_client(model.provider)

        gpu_node = "local-gpu-0"
        max_concurrency = self.settings.scheduler_max_concurrent_per_model
        if model.deployment_id is not None:
            deployment = await self.session.get(ModelDeployment, model.deployment_id)
            if deployment is not None:
                gpu_node = deployment.gpu_node
                max_concurrency = deployment.max_concurrency

        return ResolvedModelRoute(
            model=model,
            provider_record=model.provider,
            provider_client=client,
            gpu_node=gpu_node,
            max_model_concurrency=max_concurrency,
        )
