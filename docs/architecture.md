# AxiomDev Architecture

AxiomDev is a self-hosted, multi-tenant AI inference platform exposing OpenAI-compatible APIs while isolating control-plane management from GPU inference execution.

## System Topology

```text
Clients (VS Code Extensions, Python/Node SDKs, CLI, Agents, Dashboard)
        │ HTTPS
        ▼
Public Ingress (Nginx TLS / Cloudflare Tunnel — blocks /metrics & internal ports)
        │
        ▼
FastAPI API Gateway (app/main.py)
  ├── Middleware: RequestContext (X-Request-ID + JSON logs + HTTP metrics),
  │               BodySizeLimit (413), SecurityHeaders, CORS
  ├── Auth: Dashboard/Admin JWT (Argon2id + rotating refresh tokens)
  │         Customer Inference API Keys (HMAC-SHA256 + scopes + immediate revocation)
  ├── Rate Limiter & Quota Guard (Redis atomic Lua scripts, fail-closed on outage)
  ├── Model Registry & Router (aliases, visibility, capabilities, health)
  └── Inference Scheduler (per-model & per-GPU concurrency, priority queue, backpressure)
        │
        ▼
Inference Provider Abstraction (app/modules/providers/)
  ├── OllamaProvider (/api/tags, /api/show, /api/chat, /api/generate, /api/embed)
  ├── VLLMProvider (/health, /v1/models, /v1/chat/completions, /v1/embeddings)
  └── OpenAICompatibleProvider (generic remote/local OpenAI-compatible backends)
        │
        ▼
Supporting Infrastructure (internal Docker network only)
  ├── PostgreSQL 16 (24 normalized tables via SQLAlchemy 2.x async + Alembic)
  ├── Redis 7 (rate limiting, concurrency leases, monthly token budgets, ARQ queue)
  ├── ARQ Background Workers (expired key cleanup, health/sync, billing, audit pruning)
  ├── Non-blocking GPU Monitor (NVML / nvidia-smi background poller)
  └── Prometheus + Alert Rules + Grafana Dashboard
```

## Layering & Boundaries

- **API Controllers (`app/api/v1/`, `app/api/platform/`):** Thin HTTP adapters handling request parsing, DI, and status/header formatting.
- **Domain Services (`app/modules/*/service.py`):** Enforce tenant isolation (`organization_id`), RBAC (`OrgPermission`), validation, and transactional business logic.
- **Database & Migrations (`app/database/`, `migrations/`):** Async SQLAlchemy 2.x ORM models with UUID primary keys, strict FKs, composite indexes, and Alembic migrations.
- **Inference Plane Decoupling:** API routes never talk directly to Ollama; they resolve a `RegisteredModel` -> `ModelProvider` -> `BaseInferenceProvider` through `ProviderRegistry`. Internal provider URLs are never returned to API customers.
