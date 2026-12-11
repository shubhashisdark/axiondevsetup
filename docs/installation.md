# Installation & Local Development Guide

## Prerequisites

- **Python:** 3.11+ (3.12+ recommended; Docker runtime uses `python:3.12-slim`)
- **PostgreSQL:** 16+ (or Docker Compose)
- **Redis:** 7+ (or Docker Compose)
- **Inference Backend:** Local Ollama (`http://127.0.0.1:11434`), vLLM, or any OpenAI-compatible server

## 1. Clone and Setup Virtual Environment

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

Optional extras:
- NVIDIA NVML support: `pip install -e ".[gpu]"`
- OpenTelemetry tracing: `pip install -e ".[otel]"`

## 2. Configure Environment

Copy `.env.example` to `.env` and replace placeholder secrets:

```bash
cp .env.example .env
```

Generate strong secrets (Linux/macOS or Python):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Set `JWT_SECRET_KEY`, `API_KEY_PEPPER`, and `METRICS_AUTH_TOKEN` in `.env`. In `staging` or `production`, AxiomDev refuses to start if placeholder secrets, wildcard `*` CORS, or `APP_DEBUG=true` are set.

## 3. Run Database Migrations & Bootstrap Superadmin

```bash
alembic upgrade head

# Create initial superadmin & seed Free/Pro/Pay-As-You-Go plans:
AXIOMDEV_ADMIN_EMAIL=admin@yourdomain.com \
AXIOMDEV_ADMIN_PASSWORD="ReplaceWithStrongPassword!2026" \
python scripts/bootstrap_admin.py
```

## 4. Start API & Background Worker

```bash
# Terminal 1: FastAPI Gateway
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: ARQ Redis Background Worker
arq app.workers.worker.WorkerSettings
```

## 5. Run Verification Tests & Linting

```bash
ruff check app tests scripts
pytest -v
```

To execute opt-in live PostgreSQL, Redis, and Ollama integration tests:

```bash
AXIOMDEV_LIVE_POSTGRES_URL="postgresql+asyncpg://axiomdev:pass@localhost:5432/axiomdev" \
AXIOMDEV_LIVE_REDIS_URL="redis://localhost:6379/0" \
AXIOMDEV_LIVE_OLLAMA_URL="http://127.0.0.1:11434" \
pytest tests/integration/test_live_services.py -v
```
