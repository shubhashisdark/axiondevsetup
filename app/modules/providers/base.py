"""Abstract base interface for all AxiomDev inference providers."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.exceptions import (
    ModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedParameterError,
)
from app.core.security import validate_outbound_url
from app.modules.providers.schemas import (
    ProviderChatRequest,
    ProviderChatResponse,
    ProviderCompletionRequest,
    ProviderCompletionResponse,
    ProviderConfig,
    ProviderEmbeddingRequest,
    ProviderEmbeddingResponse,
    ProviderHealth,
    ProviderModelInfo,
    ProviderStreamChunk,
)

logger = logging.getLogger(__name__)

_TRANSIENT_STATUS_CODES = frozenset({502, 503, 504})


class BaseInferenceProvider(ABC):
    """Abstract provider decoupling AxiomDev gateway from concrete inference engines."""

    provider_type: str = "base"

    def __init__(
        self,
        config: ProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        validated_url = validate_outbound_url(
            config.base_url, allow_private=config.allow_private_urls
        )
        self.config = ProviderConfig(
            name=config.name,
            provider_type=config.provider_type,
            base_url=validated_url,
            api_key=config.api_key,
            connect_timeout_seconds=config.connect_timeout_seconds,
            request_timeout_seconds=config.request_timeout_seconds,
            max_retries=config.max_retries,
            allow_private_urls=config.allow_private_urls,
            extra=dict(config.extra),
        )
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers=headers,
            timeout=httpx.Timeout(
                connect=self.config.connect_timeout_seconds,
                read=self.config.request_timeout_seconds,
                write=self.config.request_timeout_seconds,
                pool=self.config.connect_timeout_seconds,
            ),
            transport=transport,
        )

    async def close(self) -> None:
        """Close the dedicated HTTP client."""
        await self._client.aclose()

    async def _request_with_retries(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        retryable: bool = True,
    ) -> httpx.Response:
        """Execute an HTTP request with bounded retries for transient pre-response failures."""
        attempts = (self.config.max_retries + 1) if retryable else 1
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                response = await self._client.request(method, path, json=json_body)
                if response.status_code in _TRANSIENT_STATUS_CODES and attempt < attempts:
                    await asyncio.sleep(min(0.25 * (2 ** (attempt - 1)), 2.0))
                    continue
                return response
            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning(
                    "Inference provider request timed out",
                    extra={"provider": self.config.name, "attempt": attempt},
                )
                if attempt < attempts:
                    await asyncio.sleep(min(0.25 * (2 ** (attempt - 1)), 2.0))
                    continue
                raise ProviderTimeoutError(
                    "The inference backend timed out while processing the request."
                ) from exc
            except httpx.HTTPError as exc:
                last_exc = exc
                logger.warning(
                    "Inference provider transport error",
                    extra={
                        "provider": self.config.name,
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                    },
                )
                if attempt < attempts:
                    await asyncio.sleep(min(0.25 * (2 ** (attempt - 1)), 2.0))
                    continue
                raise ProviderUnavailableError(
                    "The inference backend is currently unavailable."
                ) from exc

        raise ProviderUnavailableError("The inference backend failed to respond.") from last_exc

    def _translate_error_response(self, response: httpx.Response, *, model: str = "") -> None:
        """Translate upstream HTTP errors into sanitized AxiomError instances."""
        if response.status_code < 400:
            return
        if response.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{model}' is not available on the configured runtime."
                if model
                else "Requested model was not found on the configured runtime."
            )
        if response.status_code == 400:
            raise UnsupportedParameterError(
                "The inference backend rejected one or more request parameters."
            )
        if response.status_code in {408, 504}:
            raise ProviderTimeoutError("The inference backend timed out.")
        raise ProviderUnavailableError("The inference backend returned an unexpected error.")

    @abstractmethod
    async def list_models(self) -> list[ProviderModelInfo]:
        """List models currently available on the backend."""

    @abstractmethod
    async def model_details(self, model_name: str) -> ProviderModelInfo:
        """Fetch metadata for a specific model on the backend."""

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Check whether the backend is reachable and responsive."""

    @abstractmethod
    async def chat_completion(self, request: ProviderChatRequest) -> ProviderChatResponse:
        """Execute a non-streaming chat completion."""

    @abstractmethod
    def stream_chat_completion(
        self, request: ProviderChatRequest
    ) -> AsyncIterator[ProviderStreamChunk]:
        """Stream incremental chat completion chunks."""

    @abstractmethod
    async def completion(self, request: ProviderCompletionRequest) -> ProviderCompletionResponse:
        """Execute a non-streaming text completion."""

    async def embeddings(self, request: ProviderEmbeddingRequest) -> ProviderEmbeddingResponse:
        """Generate vector embeddings if supported by the backend."""
        raise UnsupportedParameterError(
            f"Provider '{self.config.name}' does not support embeddings."
        )

    async def load_model(self, model_name: str) -> dict[str, Any]:
        """Load/warm a model into backend memory if supported."""
        raise UnsupportedParameterError(
            f"Provider '{self.config.name}' does not support explicit model loading."
        )

    async def unload_model(self, model_name: str) -> dict[str, Any]:
        """Unload a model from backend memory if supported."""
        raise UnsupportedParameterError(
            f"Provider '{self.config.name}' does not support explicit model unloading."
        )
