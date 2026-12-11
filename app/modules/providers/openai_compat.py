"""OpenAI-compatible and vLLM inference provider adapters."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.exceptions import (
    ModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.modules.providers.base import BaseInferenceProvider
from app.modules.providers.schemas import (
    ProviderChatRequest,
    ProviderChatResponse,
    ProviderCompletionRequest,
    ProviderCompletionResponse,
    ProviderEmbeddingRequest,
    ProviderEmbeddingResponse,
    ProviderHealth,
    ProviderModelInfo,
    ProviderStreamChunk,
    TokenUsage,
    estimate_token_count,
)


class OpenAICompatibleProvider(BaseInferenceProvider):
    """Adapter for any OpenAI-compatible inference backend."""

    provider_type = "openai_compatible"

    async def list_models(self) -> list[ProviderModelInfo]:
        response = await self._request_with_retries("GET", "/v1/models", retryable=True)
        self._translate_error_response(response)
        data = response.json()
        models: list[ProviderModelInfo] = []
        for item in data.get("data", []):
            model_id = str(item.get("id", ""))
            if not model_id:
                continue
            models.append(
                ProviderModelInfo(
                    id=model_id,
                    name=model_id,
                    provider_name=self.config.name,
                    provider_type=self.provider_type,
                    context_window=item.get("max_model_len"),
                    details=item,
                )
            )
        return models

    async def model_details(self, model_name: str) -> ProviderModelInfo:
        response = await self._request_with_retries(
            "GET", f"/v1/models/{model_name}", retryable=True
        )
        if response.status_code == 404:
            raise ModelNotFoundError(f"Model '{model_name}' not found on backend.")
        self._translate_error_response(response, model=model_name)
        item = response.json()
        return ProviderModelInfo(
            id=str(item.get("id") or model_name),
            name=str(item.get("id") or model_name),
            provider_name=self.config.name,
            provider_type=self.provider_type,
            context_window=item.get("max_model_len"),
            details=item,
        )

    async def health_check(self) -> ProviderHealth:
        start = time.perf_counter()
        try:
            models = await self.list_models()
            latency = round((time.perf_counter() - start) * 1000.0, 2)
            return ProviderHealth(
                provider_name=self.config.name,
                provider_type=self.provider_type,
                healthy=True,
                latency_ms=latency,
                detail="ok",
                models_count=len(models),
            )
        except Exception as exc:  # noqa: BLE001
            latency = round((time.perf_counter() - start) * 1000.0, 2)
            return ProviderHealth(
                provider_name=self.config.name,
                provider_type=self.provider_type,
                healthy=False,
                latency_ms=latency,
                detail=type(exc).__name__,
            )

    @staticmethod
    def _build_chat_payload(request: ProviderChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "stream": stream,
        }
        for attr in (
            "temperature",
            "top_p",
            "max_tokens",
            "stop",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "response_format",
            "tools",
            "tool_choice",
        ):
            val = getattr(request, attr)
            if val is not None:
                payload[attr] = val
        if stream and request.include_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _parse_usage(
        raw_usage: dict[str, Any] | None,
        *,
        fallback_prompt: str,
        fallback_output: str,
    ) -> TokenUsage:
        if isinstance(raw_usage, dict) and "prompt_tokens" in raw_usage:
            prompt_t = int(raw_usage.get("prompt_tokens", 0))
            comp_t = int(raw_usage.get("completion_tokens", 0))
            total_t = int(raw_usage.get("total_tokens", prompt_t + comp_t))
            return TokenUsage(
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=total_t,
                estimated=False,
            )
        est_p = estimate_token_count(fallback_prompt)
        est_c = estimate_token_count(fallback_output)
        return TokenUsage(
            prompt_tokens=est_p,
            completion_tokens=est_c,
            total_tokens=est_p + est_c,
            estimated=True,
        )

    async def chat_completion(self, request: ProviderChatRequest) -> ProviderChatResponse:
        payload = self._build_chat_payload(request, stream=False)
        response = await self._request_with_retries(
            "POST", "/v1/chat/completions", json_body=payload, retryable=False
        )
        self._translate_error_response(response, model=request.model)
        data = response.json()
        choices = data.get("choices") or [{}]
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        tool_calls = message.get("tool_calls")
        finish_reason = str(choice.get("finish_reason") or "stop")
        prompt_text = " ".join(str(m.get("content") or "") for m in request.messages)
        usage = self._parse_usage(
            data.get("usage"),
            fallback_prompt=prompt_text,
            fallback_output=str(content or ""),
        )
        return ProviderChatResponse(
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            tool_calls=tool_calls,
            model=str(data.get("model") or request.model),
        )

    async def stream_chat_completion(
        self, request: ProviderChatRequest
    ) -> AsyncIterator[ProviderStreamChunk]:
        payload = self._build_chat_payload(request, stream=True)
        prompt_text = " ".join(str(m.get("content") or "") for m in request.messages)
        accumulated: list[str] = []
        last_usage: TokenUsage | None = None
        sent_role = False

        try:
            async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    self._translate_error_response(resp, model=request.model)

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    data = json.loads(body)
                    if data.get("usage"):
                        last_usage = self._parse_usage(
                            data["usage"],
                            fallback_prompt=prompt_text,
                            fallback_output="".join(accumulated),
                        )
                    choices = data.get("choices") or []
                    if not choices:
                        if last_usage is not None:
                            yield ProviderStreamChunk(usage=last_usage)
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    role = delta.get("role")
                    if role and not sent_role:
                        sent_role = True
                        yield ProviderStreamChunk(delta_role=str(role))
                    elif not sent_role and (delta.get("content") or delta.get("tool_calls")):
                        sent_role = True
                        yield ProviderStreamChunk(delta_role="assistant")

                    if delta.get("content"):
                        piece = str(delta["content"])
                        accumulated.append(piece)
                        yield ProviderStreamChunk(delta_content=piece)
                    if delta.get("tool_calls"):
                        yield ProviderStreamChunk(delta_tool_calls=delta["tool_calls"])
                    if choice.get("finish_reason"):
                        usage = last_usage or self._parse_usage(
                            None,
                            fallback_prompt=prompt_text,
                            fallback_output="".join(accumulated),
                        )
                        yield ProviderStreamChunk(
                            finish_reason=str(choice["finish_reason"]),
                            usage=usage,
                        )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Streaming inference timed out on backend.") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "Connection to inference backend failed during streaming."
            ) from exc

    async def completion(self, request: ProviderCompletionRequest) -> ProviderCompletionResponse:
        payload: dict[str, Any] = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
        }
        for attr in ("temperature", "top_p", "max_tokens", "stop", "seed"):
            val = getattr(request, attr)
            if val is not None:
                payload[attr] = val

        response = await self._request_with_retries(
            "POST", "/v1/completions", json_body=payload, retryable=False
        )
        self._translate_error_response(response, model=request.model)
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        text_out = str(choice.get("text") or "")
        usage = self._parse_usage(
            data.get("usage"),
            fallback_prompt=request.prompt,
            fallback_output=text_out,
        )
        return ProviderCompletionResponse(
            text=text_out,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=usage,
            model=str(data.get("model") or request.model),
        )

    async def embeddings(self, request: ProviderEmbeddingRequest) -> ProviderEmbeddingResponse:
        response = await self._request_with_retries(
            "POST",
            "/v1/embeddings",
            json_body={"model": request.model, "input": request.inputs},
            retryable=True,
        )
        self._translate_error_response(response, model=request.model)
        data = response.json()
        sorted_items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
        vectors = [item["embedding"] for item in sorted_items]
        usage = self._parse_usage(
            data.get("usage"),
            fallback_prompt=" ".join(request.inputs),
            fallback_output="",
        )
        return ProviderEmbeddingResponse(
            embeddings=vectors,
            usage=usage,
            model=str(data.get("model") or request.model),
        )


class VLLMProvider(OpenAICompatibleProvider):
    """vLLM inference provider with native /health probe support."""

    provider_type = "vllm"

    async def health_check(self) -> ProviderHealth:
        start = time.perf_counter()
        try:
            resp = await self._request_with_retries("GET", "/health", retryable=True)
            latency = round((time.perf_counter() - start) * 1000.0, 2)
            if resp.status_code == 200:
                models = await self.list_models()
                return ProviderHealth(
                    provider_name=self.config.name,
                    provider_type=self.provider_type,
                    healthy=True,
                    latency_ms=latency,
                    detail="ok",
                    models_count=len(models),
                )
            return ProviderHealth(
                provider_name=self.config.name,
                provider_type=self.provider_type,
                healthy=False,
                latency_ms=latency,
                detail=f"http_{resp.status_code}",
            )
        except Exception as exc:  # noqa: BLE001
            latency = round((time.perf_counter() - start) * 1000.0, 2)
            return ProviderHealth(
                provider_name=self.config.name,
                provider_type=self.provider_type,
                healthy=False,
                latency_ms=latency,
                detail=type(exc).__name__,
            )
