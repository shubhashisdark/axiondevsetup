"""Provider registry selecting and managing concrete inference backends."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.exceptions import NotFoundError, ValidationError
from app.modules.providers.base import BaseInferenceProvider
from app.modules.providers.ollama import OllamaProvider
from app.modules.providers.openai_compat import OpenAICompatibleProvider, VLLMProvider
from app.modules.providers.schemas import ProviderConfig, ProviderHealth

logger = logging.getLogger(__name__)

_PROVIDER_CLASSES: dict[str, type[BaseInferenceProvider]] = {
    "ollama": OllamaProvider,
    "vllm": VLLMProvider,
    "openai_compatible": OpenAICompatibleProvider,
}


def build_provider(
    config: ProviderConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> BaseInferenceProvider:
    """Instantiate a concrete provider from a ProviderConfig."""
    cls = _PROVIDER_CLASSES.get(config.provider_type.lower())
    if cls is None:
        raise ValidationError(
            f"Unsupported provider_type '{config.provider_type}'.",
            param="provider_type",
        )
    return cls(config, transport=transport)


class ProviderRegistry:
    """Registry holding live inference provider clients indexed by provider name."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseInferenceProvider] = {}

    def register(self, provider: BaseInferenceProvider) -> None:
        self._providers[provider.config.name] = provider

    def register_from_config(
        self,
        config: ProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> BaseInferenceProvider:
        provider = build_provider(config, transport=transport)
        self.register(provider)
        return provider

    def get(self, provider_name: str) -> BaseInferenceProvider:
        provider = self._providers.get(provider_name)
        if provider is None:
            raise NotFoundError(f"Inference provider '{provider_name}' is not registered.")
        return provider

    def has(self, provider_name: str) -> bool:
        return provider_name in self._providers

    async def unregister(self, provider_name: str) -> None:
        provider = self._providers.pop(provider_name, None)
        if provider is not None:
            await provider.close()

    def list_names(self) -> list[str]:
        return sorted(self._providers.keys())

    async def health_all(self) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for name, provider in self._providers.items():
            health: ProviderHealth = await provider.health_check()
            results[name] = {
                "provider_type": health.provider_type,
                "healthy": health.healthy,
                "latency_ms": health.latency_ms,
                "detail": health.detail,
                "models_count": health.models_count,
            }
        return results

    async def close_all(self) -> None:
        for provider in list(self._providers.values()):
            try:
                await provider.close()
            except Exception:
                logger.exception("Error closing provider %s", provider.config.name)
        self._providers.clear()
