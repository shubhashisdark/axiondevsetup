# Troubleshooting Guide

## Startup Fails with Configuration Validation Error
- **Cause:** `APP_ENV=production` or `staging` detected placeholder secrets (`dev-only` / `change-me`), wildcard `*` CORS, or `APP_DEBUG=true`.
- **Fix:** Set strong 32+ character random values for `JWT_SECRET_KEY`, `API_KEY_PEPPER`, and `METRICS_AUTH_TOKEN`, disable `APP_DEBUG`, and list explicit CORS origins.

## `503 rate_limiter_unavailable` on `/v1/*` Requests
- **Cause:** Redis is unreachable and `RATE_LIMIT_FAIL_CLOSED=true` is protecting the gateway from unthrottled access.
- **Fix:** Check Redis container health (`docker compose ps redis`), verify `REDIS_URL`, and inspect `GET /ready`.

## `502 provider_unavailable` on Chat Completions
- **Cause:** Ollama or vLLM backend is offline, restarting, or unreachable from the API container.
- **Fix:** Verify `OLLAMA_BASE_URL` (use `http://host.docker.internal:11434` when running API in Docker against host Ollama), check `GET /api/v1/admin/runtime-status` as superadmin, and confirm the model exists on the backend.

## `400 unsupported_parameter`
- **Cause:** The request used a parameter (such as `tools`, `response_format`, `stream=true` on `/v1/completions`, or `embeddings` on a chat-only model) not enabled in the model's `capabilities_json` or not supported by the selected provider.
- **Fix:** Check `GET /v1/models/{model_id}` for advertised `capabilities` or update the model record via `PATCH /api/v1/admin/models/{model_pk}` if the underlying runtime supports it.

## GPU Monitoring Shows `available: false`
- **Cause:** Host has no NVIDIA GPU, `nvidia-container-toolkit` is not enabled for the container, or `nvidia-smi` timed out.
- **Fix:** CPU-only deployments operate normally with `available: false`. On GPU hosts, deploy with `-f infrastructure/docker/docker-compose.gpu.yml` and optionally install `pip install -e ".[gpu]"`.
