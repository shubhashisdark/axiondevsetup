# AxiomDev Security Architecture

## Implemented Controls

1. **Password Security:** Argon2id (`argon2-cffi`, `time_cost=3`, `memory_cost=65536`, `parallelism=4`) with automatic rehash detection on login.
2. **API Key Lifecycle:**
   - Generated with `secrets.token_urlsafe(32)` and recognizable prefixes (`axm_live_`, `axm_test_`).
   - Displayed only once upon creation; stored solely as keyed HMAC-SHA256 digests (`API_KEY_PEPPER`) verified via constant-time `hmac.compare_digest`.
   - Supports per-key scopes, expiration timestamps, RPM overrides, monthly token quotas, and immediate revocation.
3. **Privilege Separation:** Customer API keys are rejected on dashboard JWT routes and `/api/v1/admin/*`. Admin routes strictly require a superadmin JWT (`is_superadmin=true`).
4. **Multi-Tenant Isolation & Service-Layer RBAC:** Roles (`owner`, `admin`, `developer`, `viewer`) and `organization_id` boundaries are enforced in service methods (`OrganizationService.authorize`), preventing cross-tenant reads/mutations on organizations, projects, API keys, usage, billing, and private models.
5. **Rate Limiting & Fail-Closed Protection:** Atomic Redis Lua scripts enforce RPM/RPH/RPD, concurrent request leases, and monthly token budgets. When `RATE_LIMIT_FAIL_CLOSED=true` (default), Redis outages return HTTP `503` rather than bypassing limits.
6. **SSRF, Payload, Injection & Log Safety:**
   - `validate_outbound_url` blocks non-HTTP(S) schemes, embedded credentials, cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`), and private/loopback ranges when `ALLOW_PRIVATE_PROVIDER_URLS=false`.
   - `BodySizeLimitMiddleware` rejects oversized payloads with HTTP `413`.
   - Parameterized SQLAlchemy 2.x queries prevent SQL injection.
   - `SecretScrubbingFilter` redacts API keys, Bearer tokens, and sensitive fields from all JSON logs.
   - Global exception handlers return controlled OpenAI-format JSON without internal stack traces or backend provider URLs.
7. **Billing Integrity:** Integer minor currency units (`BIGINT` cents and micro-USD), server-measured usage only, idempotent payment webhook ingestion (`provider_event_id`), and no activation of paid subscriptions prior to confirmed payment.

## Dependency Security Scanning
Run `pip-audit` or `trivy fs .` in CI before releasing container images.
