# AxiomDev AI Inference Platform

**AxiomDev** is a self-hosted, multi-tenant, developer-facing AI inference platform providing OpenAI-compatible APIs (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) backed by pluggable inference providers (Ollama, vLLM, and OpenAI-compatible runtimes).

## Key Capabilities

- **OpenAI-Compatible Gateway & Streaming:** Full non-streaming and SSE streaming (`stream=true`, initial role delta, incremental deltas, `finish_reason`, `stream_options.include_usage`, `[DONE]`, disconnect/timeout cleanup), verified against the official OpenAI Python SDK.
- **Pluggable Inference Providers:** Decoupled `BaseInferenceProvider` + `ProviderRegistry` with `OllamaProvider`, `VLLMProvider`, and `OpenAICompatibleProvider` adapters, timeouts, retries, SSRF validation, and sanitized errors.
- **Auth, API Keys & Multi-Tenant RBAC:** Argon2id password hashing, rotating refresh tokens, HMAC-SHA256 hashed API keys (`axm_live_` / `axm_test_`), immediate revocation, Organizations, Projects, Invitations, and service-layer RBAC (`owner`, `admin`, `developer`, `viewer`).
- **Model Registry & Concurrency Scheduler:** Dynamic provider discovery, model aliases, tenant visibility, per-model/per-GPU concurrency caps, priority queue, and `503` overload backpressure.
- **Usage Tracking, Rate Limiting & Quotas:** Atomic Redis Lua RPM/RPH/RPD/concurrency/monthly-token enforcement (fail-closed on Redis outage), `429` + `Retry-After`, and durable transactional `UsageRecord` persistence.
- **GPU Monitoring & Observability:** Non-blocking background NVML / `nvidia-smi` collector, structured JSON logs with automatic secret scrubbing, protected Prometheus `/metrics`, 8 alert rules, and Grafana dashboard.
- **Billing-Ready & Background Workers:** Exact integer minor-unit pricing (`BIGINT` cents / micro-USD), FIFO credits, invoice generation, idempotent payment webhooks, and ARQ Redis workers.

## Documentation

- [Architecture](docs/architecture.md)
- [Installation & Local Development](docs/installation.md)
- [API Reference & SDK / VS Code Examples](docs/api-reference.md)
- [Docker Deployment, Backup & Restore](docs/deployment.md)
- [Security Controls](docs/security.md)
- [Troubleshooting](docs/troubleshooting.md)

## Quick Start

```bash
cp .env.example .env
docker compose up -d --build
```
