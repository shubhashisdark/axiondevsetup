"""Inference orchestration service coordinating auth, quotas, routing, scheduling, and usage."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import struct
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_deps import AuthPrincipal
from app.core.config import Settings
from app.core.exceptions import (
    AxiomError,
    ProviderTimeoutError,
    UnsupportedParameterError,
)
from app.database.models.usage import RequestStatus
from app.database.session import DatabaseManager
from app.modules.inference.schemas import (
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    EmbeddingItem,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
    UsagePayload,
)
from app.modules.models.service import ModelRegistryService, ResolvedModelRoute
from app.modules.providers.registry import ProviderRegistry
from app.modules.providers.schemas import (
    ProviderChatRequest,
    ProviderCompletionRequest,
    ProviderEmbeddingRequest,
    TokenUsage,
    estimate_token_count,
)
from app.modules.quotas.service import QuotaService, RateLimitDecision, RedisRateLimiter
from app.modules.scheduling.scheduler import LocalAsyncScheduler
from app.modules.usage.service import UsageService

logger = logging.getLogger(__name__)


def _flatten_message_content(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text") or ""))
    return "\n".join(parts)


def _normalize_messages(request: ChatCompletionRequest) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for msg in request.messages:
        item: dict[str, Any] = {
            "role": "system" if msg.role == "developer" else msg.role,
            "content": _flatten_message_content(msg.content),
        }
        if msg.name:
            item["name"] = msg.name
        if msg.tool_call_id:
            item["tool_call_id"] = msg.tool_call_id
        if msg.tool_calls:
            item["tool_calls"] = msg.tool_calls
        normalized.append(item)
    return normalized


class InferenceService:
    """Execute OpenAI-compatible inference requests through AxiomDev's full control pipeline."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        db_manager: DatabaseManager,
        provider_registry: ProviderRegistry,
        scheduler: LocalAsyncScheduler,
        rate_limiter: RedisRateLimiter,
        settings: Settings,
        metrics: Any | None = None,
    ) -> None:
        self.session = session
        self.db_manager = db_manager
        self.registry = ModelRegistryService(session, provider_registry, settings)
        self.scheduler = scheduler
        self.rate_limiter = rate_limiter
        self.quotas = QuotaService(session, settings)
        self.usage = UsageService(session)
        self.settings = settings
        self.metrics = metrics

    async def _enforce_limits(
        self,
        *,
        principal: AuthPrincipal,
        estimated_input_tokens: int,
        requested_max_tokens: int | None,
    ) -> tuple[RateLimitDecision, str, str]:
        quota = await self.quotas.resolve_effective_quota(
            organization_id=principal.organization_id,
            user_id=principal.user_id,
            api_key_id=principal.api_key_id,
            api_key_rpm_override=principal.rate_limit_rpm,
            api_key_monthly_tokens_override=principal.monthly_token_quota,
        )
        self.quotas.validate_token_bounds(
            quota=quota,
            estimated_input_tokens=estimated_input_tokens,
            requested_max_tokens=requested_max_tokens,
        )

        key_scope = f"key:{principal.api_key_id or principal.user_id}"
        org_scope = f"org:{principal.organization_id}"
        decision = await self.rate_limiter.check_and_increment_windows(
            scope_key=key_scope, quota=quota
        )
        await self.rate_limiter.check_monthly_token_quota(
            scope_key=org_scope,
            monthly_limit=quota.monthly_token_quota,
            estimated_input_tokens=estimated_input_tokens,
        )
        await self.rate_limiter.acquire_concurrent(
            scope_key=key_scope, limit=quota.concurrent_limit
        )
        return decision, key_scope, org_scope

    @staticmethod
    def _validate_chat_capabilities(route: ResolvedModelRoute, body: ChatCompletionRequest) -> None:
        caps = route.model.capabilities_json or {}
        if not caps.get("chat", True):
            raise UnsupportedParameterError(
                f"Model '{route.model.model_id}' does not support chat completions.",
                param="model",
            )
        if body.stream and not caps.get("streaming", True):
            raise UnsupportedParameterError(
                f"Model '{route.model.model_id}' does not support streaming.",
                param="stream",
            )
        if body.tools and not caps.get("tools", False):
            raise UnsupportedParameterError(
                f"Model '{route.model.model_id}' does not support tool calling.",
                param="tools",
            )
        if (
            body.response_format
            and body.response_format.get("type") != "text"
            and not caps.get("response_format", False)
        ):
            raise UnsupportedParameterError(
                f"Model '{route.model.model_id}' does not support structured response_format.",
                param="response_format",
            )
        max_out = body.resolved_max_tokens()
        if max_out is not None and max_out > route.model.max_output_tokens:
            raise UnsupportedParameterError(
                f"max_tokens ({max_out}) exceeds model limit ({route.model.max_output_tokens}).",
                param="max_tokens",
            )

    def _record_metrics(
        self,
        *,
        endpoint: str,
        model_id: str,
        status_label: str,
        duration_seconds: float,
        ttft_seconds: float | None,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        if self.metrics is not None:
            self.metrics.record_inference(
                endpoint=endpoint,
                model_id=model_id,
                status=status_label,
                duration_seconds=duration_seconds,
                ttft_seconds=ttft_seconds,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

    async def chat_completion(
        self,
        *,
        body: ChatCompletionRequest,
        principal: AuthPrincipal,
        request_id: str,
    ) -> tuple[ChatCompletionResponse, dict[str, str]]:
        principal.require_scope("inference:chat")
        messages = _normalize_messages(body)
        est_input = estimate_token_count(" ".join(str(m.get("content") or "") for m in messages))

        decision, key_scope, org_scope = await self._enforce_limits(
            principal=principal,
            estimated_input_tokens=est_input,
            requested_max_tokens=body.resolved_max_tokens(),
        )
        start = time.perf_counter()
        try:
            route = await self.registry.resolve_model_for_inference(
                requested_id=body.model, organization_id=principal.organization_id
            )
            self._validate_chat_capabilities(route, body)

            provider_req = ProviderChatRequest(
                model=route.model.provider_model_id,
                messages=messages,
                temperature=body.temperature,
                top_p=body.top_p,
                max_tokens=body.resolved_max_tokens(),
                stop=body.resolved_stop(),
                presence_penalty=body.presence_penalty,
                frequency_penalty=body.frequency_penalty,
                seed=body.seed,
                response_format=body.response_format,
                tools=body.tools,
                tool_choice=body.tool_choice,
                stream=False,
            )

            async with self.scheduler.acquire(
                model_id=route.model.model_id,
                gpu_node=route.gpu_node,
                max_model_concurrency=route.max_model_concurrency,
            ):
                try:
                    result = await asyncio.wait_for(
                        route.provider_client.chat_completion(provider_req),
                        timeout=self.settings.scheduler_request_timeout_seconds,
                    )
                except TimeoutError as exc:
                    raise ProviderTimeoutError(
                        "Inference request exceeded the configured execution timeout."
                    ) from exc

            duration_ms = (time.perf_counter() - start) * 1000.0
            await self.usage.record_inference_event(
                request_id=request_id,
                organization_id=principal.organization_id,
                user_id=principal.user_id,
                project_id=principal.project_id,
                api_key_id=principal.api_key_id,
                model_id=route.model.model_id,
                model_pk=route.model.id,
                endpoint="/v1/chat/completions",
                is_streaming=False,
                status=RequestStatus.COMPLETED.value,
                http_status=200,
                input_tokens=result.usage.prompt_tokens,
                output_tokens=result.usage.completion_tokens,
                tokens_estimated=result.usage.estimated,
                duration_ms=duration_ms,
            )
            await self.rate_limiter.record_tokens_used(
                scope_key=org_scope, tokens=result.usage.total_tokens
            )
            self._record_metrics(
                endpoint="/v1/chat/completions",
                model_id=route.model.model_id,
                status_label="success",
                duration_seconds=duration_ms / 1000.0,
                ttft_seconds=None,
                input_tokens=result.usage.prompt_tokens,
                output_tokens=result.usage.completion_tokens,
            )

            response = ChatCompletionResponse(
                id=f"chatcmpl-{uuid4().hex[:24]}",
                created=int(time.time()),
                model=route.model.model_id,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatCompletionMessage(
                            role="assistant",
                            content=result.content,
                            tool_calls=result.tool_calls,
                        ),
                        finish_reason=result.finish_reason,
                    )
                ],
                usage=UsagePayload(
                    prompt_tokens=result.usage.prompt_tokens,
                    completion_tokens=result.usage.completion_tokens,
                    total_tokens=result.usage.total_tokens,
                    estimated=result.usage.estimated,
                ),
            )
            return response, decision.headers()
        except AxiomError as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            await self.usage.record_inference_event(
                request_id=request_id,
                organization_id=principal.organization_id,
                user_id=principal.user_id,
                project_id=principal.project_id,
                api_key_id=principal.api_key_id,
                model_id=body.model,
                model_pk=None,
                endpoint="/v1/chat/completions",
                is_streaming=False,
                status=RequestStatus.FAILED.value,
                http_status=exc.status_code,
                input_tokens=0,
                output_tokens=0,
                tokens_estimated=False,
                duration_ms=duration_ms,
                error_category=exc.code,
            )
            self._record_metrics(
                endpoint="/v1/chat/completions",
                model_id=body.model,
                status_label="error",
                duration_seconds=duration_ms / 1000.0,
                ttft_seconds=None,
                input_tokens=0,
                output_tokens=0,
            )
            raise
        finally:
            await self.rate_limiter.release_concurrent(scope_key=key_scope)

    async def prepare_chat_stream(
        self,
        *,
        body: ChatCompletionRequest,
        principal: AuthPrincipal,
        request_id: str,
        http_request: Request,
    ) -> tuple[AsyncIterator[str], dict[str, str]]:
        """Validate auth, quotas, and routing before starting SSE stream response."""
        principal.require_scope("inference:chat")
        messages = _normalize_messages(body)
        est_input = estimate_token_count(" ".join(str(m.get("content") or "") for m in messages))

        decision, key_scope, org_scope = await self._enforce_limits(
            principal=principal,
            estimated_input_tokens=est_input,
            requested_max_tokens=body.resolved_max_tokens(),
        )
        try:
            route = await self.registry.resolve_model_for_inference(
                requested_id=body.model, organization_id=principal.organization_id
            )
            self._validate_chat_capabilities(route, body)
        except Exception:
            await self.rate_limiter.release_concurrent(scope_key=key_scope)
            raise

        include_usage = bool(body.stream_options and body.stream_options.include_usage)
        provider_req = ProviderChatRequest(
            model=route.model.provider_model_id,
            messages=messages,
            temperature=body.temperature,
            top_p=body.top_p,
            max_tokens=body.resolved_max_tokens(),
            stop=body.resolved_stop(),
            presence_penalty=body.presence_penalty,
            frequency_penalty=body.frequency_penalty,
            seed=body.seed,
            response_format=body.response_format,
            tools=body.tools,
            tool_choice=body.tool_choice,
            stream=True,
            include_usage=include_usage,
        )

        completion_id = f"chatcmpl-{uuid4().hex[:24]}"
        created_ts = int(time.time())
        model_id = route.model.model_id
        model_pk = route.model.id

        async def _sse_generator() -> AsyncIterator[str]:
            start = time.perf_counter()
            ttft_ms: float | None = None
            final_usage = TokenUsage(
                prompt_tokens=est_input,
                completion_tokens=0,
                total_tokens=est_input,
                estimated=True,
            )
            output_chars: list[str] = []
            req_status = RequestStatus.COMPLETED.value
            error_cat: str | None = None
            http_status = 200
            sent_role = False
            sent_finish = False

            def _make_chunk(
                delta: dict[str, Any],
                finish_reason: str | None = None,
                usage: dict[str, Any] | None = None,
            ) -> str:
                payload: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_id,
                    "choices": (
                        []
                        if (usage is not None and not delta and finish_reason is None)
                        else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
                    ),
                }
                if usage is not None:
                    payload["usage"] = usage
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            try:
                async with self.scheduler.acquire(
                    model_id=model_id,
                    gpu_node=route.gpu_node,
                    max_model_concurrency=route.max_model_concurrency,
                ):
                    deadline = start + self.settings.scheduler_request_timeout_seconds
                    stream_iter = route.provider_client.stream_chat_completion(provider_req)
                    try:
                        async for chunk in stream_iter:
                            if await http_request.is_disconnected():
                                req_status = RequestStatus.CANCELLED.value
                                error_cat = "client_disconnected"
                                return

                            if time.perf_counter() > deadline:
                                raise ProviderTimeoutError(
                                    "Streaming request exceeded execution timeout."
                                )

                            if chunk.delta_role and not sent_role:
                                sent_role = True
                                yield _make_chunk({"role": chunk.delta_role})

                            if chunk.delta_content:
                                if not sent_role:
                                    sent_role = True
                                    yield _make_chunk({"role": "assistant"})
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - start) * 1000.0
                                output_chars.append(chunk.delta_content)
                                yield _make_chunk({"content": chunk.delta_content})

                            if chunk.delta_tool_calls:
                                if not sent_role:
                                    sent_role = True
                                    yield _make_chunk({"role": "assistant"})
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - start) * 1000.0
                                yield _make_chunk({"tool_calls": chunk.delta_tool_calls})

                            if chunk.usage is not None:
                                final_usage = chunk.usage

                            if chunk.finish_reason is not None:
                                sent_finish = True
                                yield _make_chunk({}, finish_reason=chunk.finish_reason)
                    finally:
                        aclose = getattr(stream_iter, "aclose", None)
                        if aclose is not None:
                            await aclose()

                    if not sent_role:
                        yield _make_chunk({"role": "assistant"})
                    if not sent_finish:
                        yield _make_chunk({}, finish_reason="stop")

                    if final_usage.estimated and output_chars:
                        est_out = estimate_token_count("".join(output_chars))
                        final_usage = TokenUsage(
                            prompt_tokens=est_input,
                            completion_tokens=est_out,
                            total_tokens=est_input + est_out,
                            estimated=True,
                        )

                    if include_usage:
                        yield _make_chunk(
                            {},
                            usage={
                                "prompt_tokens": final_usage.prompt_tokens,
                                "completion_tokens": final_usage.completion_tokens,
                                "total_tokens": final_usage.total_tokens,
                                "estimated": final_usage.estimated,
                            },
                        )
                    yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                req_status = RequestStatus.CANCELLED.value
                error_cat = "client_cancelled"
                raise
            except AxiomError as exc:
                req_status = RequestStatus.FAILED.value
                error_cat = exc.code
                http_status = exc.status_code
                err_event = {
                    "error": {
                        "message": exc.message,
                        "type": exc.error_type,
                        "code": exc.code,
                    }
                }
                yield f"data: {json.dumps(err_event)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception:
                logger.exception("Unexpected streaming inference error")
                req_status = RequestStatus.FAILED.value
                error_cat = "stream_internal_error"
                http_status = 500
                err_event = {
                    "error": {
                        "message": "An internal error occurred during streaming.",
                        "type": "server_error",
                        "code": "internal_server_error",
                    }
                }
                yield f"data: {json.dumps(err_event)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                duration_ms = (time.perf_counter() - start) * 1000.0
                await self.rate_limiter.release_concurrent(scope_key=key_scope)
                if final_usage.total_tokens > 0 and req_status == RequestStatus.COMPLETED.value:
                    await self.rate_limiter.record_tokens_used(
                        scope_key=org_scope, tokens=final_usage.total_tokens
                    )
                try:
                    async for db_sess in self.db_manager.session():
                        await UsageService(db_sess).record_inference_event(
                            request_id=request_id,
                            organization_id=principal.organization_id,
                            user_id=principal.user_id,
                            project_id=principal.project_id,
                            api_key_id=principal.api_key_id,
                            model_id=model_id,
                            model_pk=model_pk,
                            endpoint="/v1/chat/completions",
                            is_streaming=True,
                            status=req_status,
                            http_status=http_status,
                            input_tokens=final_usage.prompt_tokens,
                            output_tokens=final_usage.completion_tokens,
                            tokens_estimated=final_usage.estimated,
                            duration_ms=duration_ms,
                            ttft_ms=ttft_ms,
                            error_category=error_cat,
                        )
                except Exception:
                    logger.exception("Failed to persist streaming usage record")
                self._record_metrics(
                    endpoint="/v1/chat/completions",
                    model_id=model_id,
                    status_label="success"
                    if req_status == RequestStatus.COMPLETED.value
                    else "error",
                    duration_seconds=duration_ms / 1000.0,
                    ttft_seconds=(ttft_ms / 1000.0) if ttft_ms is not None else None,
                    input_tokens=final_usage.prompt_tokens,
                    output_tokens=final_usage.completion_tokens,
                )

        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            **decision.headers(),
        }
        return _sse_generator(), headers

    async def text_completion(
        self,
        *,
        body: CompletionRequest,
        principal: AuthPrincipal,
        request_id: str,
    ) -> tuple[CompletionResponse, dict[str, str]]:
        principal.require_scope("inference:completions")
        if body.stream:
            raise UnsupportedParameterError(
                "Streaming is not supported on /v1/completions; use /v1/chat/completions.",
                param="stream",
            )
        prompt_text = body.prompt if isinstance(body.prompt, str) else "\n".join(body.prompt)
        est_input = estimate_token_count(prompt_text)

        decision, key_scope, org_scope = await self._enforce_limits(
            principal=principal,
            estimated_input_tokens=est_input,
            requested_max_tokens=body.max_tokens,
        )
        start = time.perf_counter()
        try:
            route = await self.registry.resolve_model_for_inference(
                requested_id=body.model, organization_id=principal.organization_id
            )
            if not (route.model.capabilities_json or {}).get("completions", True):
                raise UnsupportedParameterError(
                    f"Model '{route.model.model_id}' does not support text completions.",
                    param="model",
                )
            stop_list = [body.stop] if isinstance(body.stop, str) else body.stop
            provider_req = ProviderCompletionRequest(
                model=route.model.provider_model_id,
                prompt=prompt_text,
                temperature=body.temperature,
                top_p=body.top_p,
                max_tokens=body.max_tokens,
                stop=stop_list,
                seed=body.seed,
                stream=False,
            )
            async with self.scheduler.acquire(
                model_id=route.model.model_id,
                gpu_node=route.gpu_node,
                max_model_concurrency=route.max_model_concurrency,
            ):
                result = await asyncio.wait_for(
                    route.provider_client.completion(provider_req),
                    timeout=self.settings.scheduler_request_timeout_seconds,
                )

            duration_ms = (time.perf_counter() - start) * 1000.0
            await self.usage.record_inference_event(
                request_id=request_id,
                organization_id=principal.organization_id,
                user_id=principal.user_id,
                project_id=principal.project_id,
                api_key_id=principal.api_key_id,
                model_id=route.model.model_id,
                model_pk=route.model.id,
                endpoint="/v1/completions",
                is_streaming=False,
                status=RequestStatus.COMPLETED.value,
                http_status=200,
                input_tokens=result.usage.prompt_tokens,
                output_tokens=result.usage.completion_tokens,
                tokens_estimated=result.usage.estimated,
                duration_ms=duration_ms,
            )
            await self.rate_limiter.record_tokens_used(
                scope_key=org_scope, tokens=result.usage.total_tokens
            )
            return (
                CompletionResponse(
                    id=f"cmpl-{uuid4().hex[:24]}",
                    created=int(time.time()),
                    model=route.model.model_id,
                    choices=[
                        CompletionChoice(
                            text=result.text, index=0, finish_reason=result.finish_reason
                        )
                    ],
                    usage=UsagePayload(
                        prompt_tokens=result.usage.prompt_tokens,
                        completion_tokens=result.usage.completion_tokens,
                        total_tokens=result.usage.total_tokens,
                        estimated=result.usage.estimated,
                    ),
                ),
                decision.headers(),
            )
        finally:
            await self.rate_limiter.release_concurrent(scope_key=key_scope)

    async def embeddings(
        self,
        *,
        body: EmbeddingRequest,
        principal: AuthPrincipal,
        request_id: str,
    ) -> tuple[EmbeddingResponse, dict[str, str]]:
        principal.require_scope("inference:embeddings")
        inputs = [body.input] if isinstance(body.input, str) else list(body.input)
        est_input = estimate_token_count(" ".join(inputs))

        decision, key_scope, org_scope = await self._enforce_limits(
            principal=principal,
            estimated_input_tokens=est_input,
            requested_max_tokens=None,
        )
        start = time.perf_counter()
        try:
            route = await self.registry.resolve_model_for_inference(
                requested_id=body.model, organization_id=principal.organization_id
            )
            if not (route.model.capabilities_json or {}).get("embeddings", False):
                raise UnsupportedParameterError(
                    f"Model '{route.model.model_id}' does not support embeddings.",
                    param="model",
                )
            async with self.scheduler.acquire(
                model_id=route.model.model_id,
                gpu_node=route.gpu_node,
                max_model_concurrency=route.max_model_concurrency,
            ):
                result = await asyncio.wait_for(
                    route.provider_client.embeddings(
                        ProviderEmbeddingRequest(model=route.model.provider_model_id, inputs=inputs)
                    ),
                    timeout=self.settings.scheduler_request_timeout_seconds,
                )

            duration_ms = (time.perf_counter() - start) * 1000.0
            await self.usage.record_inference_event(
                request_id=request_id,
                organization_id=principal.organization_id,
                user_id=principal.user_id,
                project_id=principal.project_id,
                api_key_id=principal.api_key_id,
                model_id=route.model.model_id,
                model_pk=route.model.id,
                endpoint="/v1/embeddings",
                is_streaming=False,
                status=RequestStatus.COMPLETED.value,
                http_status=200,
                input_tokens=result.usage.prompt_tokens,
                output_tokens=0,
                tokens_estimated=result.usage.estimated,
                duration_ms=duration_ms,
            )
            await self.rate_limiter.record_tokens_used(
                scope_key=org_scope, tokens=result.usage.total_tokens
            )

            def _format_vector(vec: list[float]) -> list[float] | str:
                if body.encoding_format == "base64":
                    packed = struct.pack(f"<{len(vec)}f", *vec)
                    return base64.b64encode(packed).decode("ascii")
                return vec

            return (
                EmbeddingResponse(
                    data=[
                        EmbeddingItem(embedding=_format_vector(vec), index=idx)
                        for idx, vec in enumerate(result.embeddings)
                    ],
                    model=route.model.model_id,
                    usage=EmbeddingUsage(
                        prompt_tokens=result.usage.prompt_tokens,
                        total_tokens=result.usage.total_tokens,
                        estimated=result.usage.estimated,
                    ),
                ),
                decision.headers(),
            )
        finally:
            await self.rate_limiter.release_concurrent(scope_key=key_scope)
