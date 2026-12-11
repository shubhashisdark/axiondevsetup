"""Phase 4 tests for Ollama, vLLM, OpenAI-compatible providers, and ProviderRegistry."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.exceptions import (
    ModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedParameterError,
    ValidationError,
)
from app.modules.providers.ollama import OllamaProvider
from app.modules.providers.openai_compat import OpenAICompatibleProvider, VLLMProvider
from app.modules.providers.registry import ProviderRegistry
from app.modules.providers.schemas import (
    ProviderChatRequest,
    ProviderCompletionRequest,
    ProviderConfig,
    ProviderEmbeddingRequest,
)

pytestmark = pytest.mark.unit


def _ollama_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "llama3.2:latest",
                            "size": 2_000_000_000,
                            "details": {"family": "llama", "parameter_size": "3B"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/show":
            body = json.loads(request.content)
            if body.get("model") == "missing-model":
                return httpx.Response(404, json={"error": "model not found"})
            return httpx.Response(
                200,
                json={
                    "model_info": {"llama.context_length": 131072},
                    "details": {"family": "llama"},
                },
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            if body.get("model") == "boom":
                return httpx.Response(500, text="internal crash at http://10.0.0.99:11434")
            if body.get("stream"):
                ndjson = "\n".join(
                    [
                        json.dumps(
                            {"message": {"role": "assistant", "content": "Hello "}, "done": False}
                        ),
                        json.dumps(
                            {"message": {"role": "assistant", "content": "world!"}, "done": False}
                        ),
                        json.dumps(
                            {
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "stop",
                                "prompt_eval_count": 12,
                                "eval_count": 4,
                            }
                        ),
                    ]
                )
                return httpx.Response(200, content=ndjson.encode("utf-8"))
            if body.get("tools"):
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "get_weather", "arguments": {"city": "NYC"}}}
                            ],
                        },
                        "done": True,
                        "prompt_eval_count": 20,
                        "eval_count": 10,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Hi from Ollama!"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            if body.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "response": "Completed text",
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 6,
                    "eval_count": 3,
                },
            )
        if request.url.path == "/api/embed":
            return httpx.Response(
                200,
                json={
                    "model": "nomic-embed-text",
                    "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                    "prompt_eval_count": 8,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_ollama_provider_full_lifecycle() -> None:
    cfg = ProviderConfig(
        name="local-ollama",
        provider_type="ollama",
        base_url="http://127.0.0.1:11434",
        allow_private_urls=True,
    )
    provider = OllamaProvider(cfg, transport=_ollama_transport())
    try:
        models = await provider.list_models()
        assert len(models) == 1
        assert models[0].id == "llama3.2:latest"

        details = await provider.model_details("llama3.2:latest")
        assert details.context_window == 131072

        with pytest.raises(ModelNotFoundError):
            await provider.model_details("missing-model")

        health = await provider.health_check()
        assert health.healthy is True
        assert health.models_count == 1

        chat = await provider.chat_completion(
            ProviderChatRequest(
                model="llama3.2:latest",
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.2,
                max_tokens=64,
                response_format={"type": "json_object"},
            )
        )
        assert chat.content == "Hi from Ollama!"
        assert chat.usage.prompt_tokens == 10
        assert chat.usage.completion_tokens == 5
        assert chat.usage.estimated is False

        tool_chat = await provider.chat_completion(
            ProviderChatRequest(
                model="llama3.2:latest",
                messages=[{"role": "user", "content": "Weather in NYC?"}],
                tools=[{"type": "function", "function": {"name": "get_weather"}}],
            )
        )
        assert tool_chat.finish_reason == "tool_calls"
        assert tool_chat.tool_calls is not None
        assert tool_chat.tool_calls[0]["function"]["name"] == "get_weather"

        with pytest.raises(UnsupportedParameterError):
            await provider.chat_completion(
                ProviderChatRequest(
                    model="llama3.2:latest",
                    messages=[{"role": "user", "content": "Hi"}],
                    tool_choice="required",
                )
            )

        chunks = [
            chunk
            async for chunk in provider.stream_chat_completion(
                ProviderChatRequest(
                    model="llama3.2:latest",
                    messages=[{"role": "user", "content": "Stream"}],
                    stream=True,
                )
            )
        ]
        assert chunks[0].delta_role == "assistant"
        combined = "".join(c.delta_content or "" for c in chunks)
        assert combined == "Hello world!"
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.total_tokens == 16

        comp = await provider.completion(
            ProviderCompletionRequest(model="llama3.2:latest", prompt="Once upon")
        )
        assert comp.text == "Completed text"

        emb = await provider.embeddings(
            ProviderEmbeddingRequest(model="nomic-embed-text", inputs=["a", "b"])
        )
        assert len(emb.embeddings) == 2
        assert emb.usage.prompt_tokens == 8

        assert (await provider.load_model("llama3.2:latest"))["status"] == "loaded"
        assert (await provider.unload_model("llama3.2:latest"))["status"] == "unloaded"

        # Internal provider URL must never leak in error message
        with pytest.raises(ProviderUnavailableError) as exc_info:
            await provider.chat_completion(
                ProviderChatRequest(model="boom", messages=[{"role": "user", "content": "x"}])
            )
        assert "10.0.0.99" not in exc_info.value.message
    finally:
        await provider.close()


async def test_vllm_and_openai_compatible_providers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test-backend-key"
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "qwen2.5-7b", "max_model_len": 32768}]}
            )
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            if body.get("stream"):
                final_evt = json.dumps(
                    {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                    }
                )
                sse = (
                    'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                    f"data: {final_evt}\n\n"
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, content=sse.encode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-7b",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "vLLM ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                },
            )
        if request.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={
                    "model": "bge-large",
                    "data": [{"index": 0, "embedding": [0.5, 0.5]}],
                    "usage": {"prompt_tokens": 2, "total_tokens": 2},
                },
            )
        return httpx.Response(404)

    cfg = ProviderConfig(
        name="gpu-vllm",
        provider_type="vllm",
        base_url="http://127.0.0.1:8001",
        api_key="test-backend-key",
        allow_private_urls=True,
    )
    vllm = VLLMProvider(cfg, transport=httpx.MockTransport(handler))
    try:
        health = await vllm.health_check()
        assert health.healthy is True
        assert health.models_count == 1

        res = await vllm.chat_completion(
            ProviderChatRequest(model="qwen2.5-7b", messages=[{"role": "user", "content": "Hi"}])
        )
        assert res.content == "vLLM ok"
        assert res.usage.total_tokens == 8

        chunks = [
            c
            async for c in vllm.stream_chat_completion(
                ProviderChatRequest(
                    model="qwen2.5-7b",
                    messages=[{"role": "user", "content": "Hi"}],
                    stream=True,
                    include_usage=True,
                )
            )
        ]
        assert any(c.delta_content == "Hi" for c in chunks)
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.total_tokens == 6

        emb = await vllm.embeddings(ProviderEmbeddingRequest(model="bge-large", inputs=["hi"]))
        assert emb.embeddings == [[0.5, 0.5]]
    finally:
        await vllm.close()


async def test_provider_timeout_and_registry_ssrf_guard() -> None:
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    provider = OpenAICompatibleProvider(
        ProviderConfig(
            name="slow-backend",
            provider_type="openai_compatible",
            base_url="https://api.example.com",
            max_retries=0,
            allow_private_urls=False,
        ),
        transport=httpx.MockTransport(timeout_handler),
    )
    try:
        with pytest.raises(ProviderTimeoutError):
            await provider.chat_completion(
                ProviderChatRequest(model="m", messages=[{"role": "user", "content": "hi"}])
            )
    finally:
        await provider.close()

    registry = ProviderRegistry()
    with pytest.raises(ValidationError):
        registry.register_from_config(
            ProviderConfig(
                name="evil-ssrf",
                provider_type="ollama",
                base_url="http://169.254.169.254/latest/meta-data",
                allow_private_urls=True,
            )
        )
