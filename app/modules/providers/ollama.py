"""Ollama inference provider adapter using Ollama's native async HTTP API."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import httpx

from app.core.exceptions import (
    ModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedParameterError,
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

logger = logging.getLogger(__name__)


class OllamaProvider(BaseInferenceProvider):
    """Concrete inference provider communicating with an Ollama runtime."""

    provider_type = "ollama"

    async def list_models(self) -> list[ProviderModelInfo]:
        response = await self._request_with_retries("GET", "/api/tags", retryable=True)
        self._translate_error_response(response)
        data = response.json()
        models: list[ProviderModelInfo] = []
        for item in data.get("models", []):
            name = str(item.get("name", ""))
            if not name:
                continue
            models.append(
                ProviderModelInfo(
                    id=name,
                    name=name,
                    provider_name=self.config.name,
                    provider_type=self.provider_type,
                    size_bytes=item.get("size"),
                    details=item.get("details") or {},
                )
            )
        return models

    async def model_details(self, model_name: str) -> ProviderModelInfo:
        response = await self._request_with_retries(
            "POST", "/api/show", json_body={"model": model_name}, retryable=True
        )
        if response.status_code == 404:
            raise ModelNotFoundError(f"Model '{model_name}' not found on Ollama runtime.")
        self._translate_error_response(response, model=model_name)
        data = response.json()
        model_info = data.get("model_info") or {}
        context_window: int | None = None
        for key, value in model_info.items():
            if key.endswith(".context_length") and isinstance(value, int):
                context_window = value
                break
        return ProviderModelInfo(
            id=model_name,
            name=model_name,
            provider_name=self.config.name,
            provider_type=self.provider_type,
            context_window=context_window,
            details={
                "details": data.get("details") or {},
                "parameters": data.get("parameters"),
                "template": bool(data.get("template")),
            },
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

    def _build_ollama_options(self, request: ProviderChatRequest) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.stop:
            options["stop"] = request.stop
        if request.presence_penalty is not None:
            options["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty is not None:
            options["frequency_penalty"] = request.frequency_penalty
        if request.seed is not None:
            options["seed"] = request.seed
        return options

    def _build_chat_payload(self, request: ProviderChatRequest, *, stream: bool) -> dict[str, Any]:
        if request.tool_choice not in (None, "auto"):
            raise UnsupportedParameterError(
                "Ollama provider currently supports only tool_choice='auto' or omitted.",
                param="tool_choice",
            )

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "stream": stream,
        }
        options = self._build_ollama_options(request)
        if options:
            payload["options"] = options

        if request.response_format:
            fmt_type = request.response_format.get("type")
            if fmt_type == "json_object":
                payload["format"] = "json"
            elif fmt_type == "json_schema" and isinstance(
                request.response_format.get("json_schema"), dict
            ):
                schema = request.response_format["json_schema"].get("schema")
                if schema:
                    payload["format"] = schema
            elif fmt_type != "text":
                raise UnsupportedParameterError(
                    f"Unsupported response_format type '{fmt_type}' for Ollama provider.",
                    param="response_format",
                )

        if request.tools:
            payload["tools"] = request.tools

        return payload

    @staticmethod
    def _normalize_tool_calls(
        raw_calls: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        if not raw_calls:
            return None
        normalized: list[dict[str, Any]] = []
        for idx, call in enumerate(raw_calls):
            fn = call.get("function") or {}
            args = fn.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args)
            normalized.append(
                {
                    "id": call.get("id") or f"call_{uuid4().hex[:20]}",
                    "index": idx,
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name", "")),
                        "arguments": args_str,
                    },
                }
            )
        return normalized

    @staticmethod
    def _extract_usage(
        data: dict[str, Any],
        *,
        fallback_prompt_text: str,
        fallback_output_text: str,
    ) -> TokenUsage:
        prompt_eval = data.get("prompt_eval_count")
        eval_count = data.get("eval_count")
        if isinstance(prompt_eval, int) and isinstance(eval_count, int):
            return TokenUsage(
                prompt_tokens=prompt_eval,
                completion_tokens=eval_count,
                total_tokens=prompt_eval + eval_count,
                estimated=False,
            )
        est_prompt = estimate_token_count(fallback_prompt_text)
        est_output = estimate_token_count(fallback_output_text)
        return TokenUsage(
            prompt_tokens=est_prompt,
            completion_tokens=est_output,
            total_tokens=est_prompt + est_output,
            estimated=True,
        )

    async def chat_completion(self, request: ProviderChatRequest) -> ProviderChatResponse:
        payload = self._build_chat_payload(request, stream=False)
        # Non-idempotent inference: do not blindly retry after ambiguous failure
        response = await self._request_with_retries(
            "POST", "/api/chat", json_body=payload, retryable=False
        )
        self._translate_error_response(response, model=request.model)
        data = response.json()

        message = data.get("message") or {}
        content = message.get("content")
        tool_calls = self._normalize_tool_calls(message.get("tool_calls"))
        finish_reason = "tool_calls" if tool_calls else str(data.get("done_reason") or "stop")
        if finish_reason == "length":
            finish_reason = "length"
        elif finish_reason not in {"stop", "length", "tool_calls"}:
            finish_reason = "stop"

        prompt_text = " ".join(str(m.get("content") or "") for m in request.messages)
        usage = self._extract_usage(
            data,
            fallback_prompt_text=prompt_text,
            fallback_output_text=str(content or ""),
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
        accumulated_output: list[str] = []

        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._translate_error_response(response, model=request.model)

                sent_role = False
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    message = data.get("message") or {}
                    content_piece = message.get("content") or ""
                    tool_calls = self._normalize_tool_calls(message.get("tool_calls"))

                    if not sent_role:
                        sent_role = True
                        yield ProviderStreamChunk(delta_role="assistant")

                    if content_piece:
                        accumulated_output.append(content_piece)
                        yield ProviderStreamChunk(delta_content=content_piece)

                    if tool_calls:
                        yield ProviderStreamChunk(delta_tool_calls=tool_calls)

                    if data.get("done"):
                        raw_reason = data.get("done_reason") or "stop"
                        finish_reason = (
                            "tool_calls"
                            if tool_calls
                            else ("length" if raw_reason == "length" else "stop")
                        )
                        usage = self._extract_usage(
                            data,
                            fallback_prompt_text=prompt_text,
                            fallback_output_text="".join(accumulated_output),
                        )
                        yield ProviderStreamChunk(finish_reason=finish_reason, usage=usage)
                        return
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Streaming inference timed out on backend.") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "Connection to inference backend failed during streaming."
            ) from exc

    async def completion(self, request: ProviderCompletionRequest) -> ProviderCompletionResponse:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.stop:
            options["stop"] = request.stop
        if request.seed is not None:
            options["seed"] = request.seed

        payload: dict[str, Any] = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
        }
        if options:
            payload["options"] = options

        response = await self._request_with_retries(
            "POST", "/api/generate", json_body=payload, retryable=False
        )
        self._translate_error_response(response, model=request.model)
        data = response.json()
        text_out = str(data.get("response") or "")
        finish_reason = "length" if data.get("done_reason") == "length" else "stop"
        usage = self._extract_usage(
            data,
            fallback_prompt_text=request.prompt,
            fallback_output_text=text_out,
        )
        return ProviderCompletionResponse(
            text=text_out,
            finish_reason=finish_reason,
            usage=usage,
            model=str(data.get("model") or request.model),
        )

    async def embeddings(self, request: ProviderEmbeddingRequest) -> ProviderEmbeddingResponse:
        response = await self._request_with_retries(
            "POST",
            "/api/embed",
            json_body={"model": request.model, "input": request.inputs},
            retryable=True,
        )
        self._translate_error_response(response, model=request.model)
        data = response.json()
        vectors = data.get("embeddings") or []
        prompt_tokens = data.get("prompt_eval_count")
        if isinstance(prompt_tokens, int):
            usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=prompt_tokens,
                estimated=False,
            )
        else:
            est = estimate_token_count(" ".join(request.inputs))
            usage = TokenUsage(
                prompt_tokens=est, completion_tokens=0, total_tokens=est, estimated=True
            )
        return ProviderEmbeddingResponse(
            embeddings=vectors,
            usage=usage,
            model=str(data.get("model") or request.model),
        )

    async def load_model(self, model_name: str) -> dict[str, Any]:
        """Warm/load a model into Ollama GPU memory using keep_alive."""
        response = await self._request_with_retries(
            "POST",
            "/api/generate",
            json_body={"model": model_name, "prompt": "", "keep_alive": "15m", "stream": False},
            retryable=False,
        )
        self._translate_error_response(response, model=model_name)
        return {"model": model_name, "status": "loaded"}

    async def unload_model(self, model_name: str) -> dict[str, Any]:
        """Unload a model from Ollama GPU memory immediately (keep_alive=0)."""
        response = await self._request_with_retries(
            "POST",
            "/api/generate",
            json_body={"model": model_name, "prompt": "", "keep_alive": 0, "stream": False},
            retryable=False,
        )
        self._translate_error_response(response, model=model_name)
        return {"model": model_name, "status": "unloaded"}
