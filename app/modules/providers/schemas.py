"""Normalized provider configuration and inference DTOs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Runtime configuration for an inference provider client."""

    name: str
    provider_type: str
    base_url: str
    api_key: str | None = None
    connect_timeout_seconds: float = 10.0
    request_timeout_seconds: float = 300.0
    max_retries: int = 2
    allow_private_urls: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TokenUsage:
    """Normalized token accounting with explicit estimation marker."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


@dataclass(slots=True)
class ProviderModelInfo:
    """Normalized model metadata discovered from an inference backend."""

    id: str
    name: str
    provider_name: str
    provider_type: str
    size_bytes: int | None = None
    context_window: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProviderHealth:
    """Health status snapshot for an inference backend."""

    provider_name: str
    provider_type: str
    healthy: bool
    latency_ms: float
    detail: str
    models_count: int | None = None


@dataclass(slots=True)
class ProviderChatRequest:
    """Normalized chat completion request sent to a provider."""

    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    stream: bool = False
    include_usage: bool = False


@dataclass(slots=True)
class ProviderChatResponse:
    """Normalized non-streaming chat completion response."""

    content: str | None
    finish_reason: str
    usage: TokenUsage
    tool_calls: list[dict[str, Any]] | None = None
    model: str = ""


@dataclass(slots=True)
class ProviderStreamChunk:
    """Incremental chunk emitted during streaming chat completion."""

    delta_content: str | None = None
    delta_role: str | None = None
    delta_tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    usage: TokenUsage | None = None


@dataclass(slots=True)
class ProviderCompletionRequest:
    """Normalized text completion request."""

    model: str
    prompt: str
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    seed: int | None = None
    stream: bool = False


@dataclass(slots=True)
class ProviderCompletionResponse:
    """Normalized text completion response."""

    text: str
    finish_reason: str
    usage: TokenUsage
    model: str = ""


@dataclass(slots=True)
class ProviderEmbeddingRequest:
    """Normalized embedding request."""

    model: str
    inputs: list[str]


@dataclass(slots=True)
class ProviderEmbeddingResponse:
    """Normalized embedding response."""

    embeddings: list[list[float]]
    usage: TokenUsage
    model: str = ""


def estimate_token_count(text: str) -> int:
    """Conservative heuristic (~4 chars/token) used ONLY when a provider omits counts."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)
