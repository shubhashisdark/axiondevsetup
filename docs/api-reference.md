# AxiomDev API Reference & SDK Integration

Interactive OpenAPI documentation is available at `/docs` and `/redoc` in development mode.

## Authentication Models

1. **Dashboard & Platform Management (`/api/v1/*`):** `Authorization: Bearer <JWT access token>` obtained from `POST /api/v1/auth/register` or `POST /api/v1/auth/login`. Customer API keys are rejected on dashboard endpoints.
2. **Admin Control Plane (`/api/v1/admin/*`):** Requires a superadmin JWT (`is_superadmin=true`). Customer API keys and non-admin JWTs are always rejected.
3. **OpenAI-Compatible Inference (`/v1/*`):** `Authorization: Bearer axm_live_<...>` (or `X-API-Key: axm_live_<...>`). Keys are shown once at creation, stored as HMAC-SHA256 digests, and can be revoked immediately.
4. **Prometheus Metrics (`GET /metrics`):** Protected by internal `Authorization: Bearer <METRICS_AUTH_TOKEN>` and blocked on public Nginx ingress.

---

## Key Endpoints

### OpenAI-Compatible Inference (`/v1`)
- `GET /v1/models` — List active, ready models visible to the API key's organization.
- `GET /v1/models/{model_id}` — Retrieve model details (supports canonical IDs and aliases).
- `POST /v1/chat/completions` — Chat completions (`stream=false` and SSE `stream=true` with `stream_options.include_usage`, `tools`, `response_format`, `temperature`, `top_p`, `max_tokens`/`max_completion_tokens`, `stop`, `seed`, penalties).
- `POST /v1/completions` — Non-streaming text completions.
- `POST /v1/embeddings` — Vector embeddings for embedding-capable models.

### Platform & Governance (`/api/v1`)
- Auth: `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/refresh`, `POST /api/v1/auth/logout`, `POST /api/v1/auth/verify-email`
- Users: `GET /api/v1/users/me`
- API Keys: `POST /api/v1/keys`, `GET /api/v1/keys`, `GET /api/v1/keys/{key_id}/usage`, `DELETE /api/v1/keys/{key_id}`
- Organizations & Projects: `POST/GET /api/v1/organizations`, `GET/PATCH /api/v1/organizations/{org_id}`, `GET/PATCH/DELETE /api/v1/organizations/{org_id}/members...`, `POST /api/v1/organizations/{org_id}/invitations`, `POST /api/v1/invitations/accept`, `POST/GET /api/v1/organizations/{org_id}/projects`
- Usage: `GET /api/v1/usage`, `GET /api/v1/usage/summary`, `GET /api/v1/usage/requests`
- Billing: `GET /api/v1/billing/plans`, `GET /api/v1/billing/summary`, `POST /api/v1/billing/subscriptions`, plus admin plan/pricing/credit/invoice/webhook endpoints.
- Admin: `GET /api/v1/admin/gpu`, `GET /api/v1/admin/system`, `GET /api/v1/admin/runtime-status`, `POST/GET /api/v1/admin/providers`, `POST /api/v1/admin/providers/{id}/discover`, `POST/GET/PATCH /api/v1/admin/models`, `POST /api/v1/admin/models/{id}/aliases`, `POST /api/v1/admin/models/{id}/health`

---

## Error Format & Rate Limit Headers

Errors follow the OpenAI JSON structure:
```json
{
  "error": {
    "message": "Rate limit exceeded (RPM: 60 requests).",
    "type": "rate_limit_error",
    "param": null,
    "code": "rate_limit_exceeded"
  },
  "request_id": "req_8c4e..."
}
```
Responses include `X-Request-ID`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, and `Retry-After` on `429` / `503`.

---

## Client Examples

### curl (Streaming)
```bash
curl -N https://api.yourdomain.com/v1/chat/completions \
  -H "Authorization: Bearer axm_live_YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "axiom/llama3.2",
    "messages": [{"role": "user", "content": "Hello AxiomDev!"}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

### Python (`openai` SDK)
```python
from openai import OpenAI

client = OpenAI(
    api_key="axm_live_YOUR_KEY",
    base_url="https://api.yourdomain.com/v1",
)

resp = client.chat.completions.create(
    model="axiom/llama3.2",
    messages=[{"role": "user", "content": "Write a Python binary search."}],
)
print(resp.choices[0].message.content)
```

### Node.js / TypeScript (`openai` SDK)
```javascript
import OpenAI from "openai";

const client = new OpenAI({
  apiKey: process.env.AXIOMDEV_API_KEY,
  baseURL: "https://api.yourdomain.com/v1",
});

const stream = await client.chat.completions.create({
  model: "axiom/llama3.2",
  messages: [{ role: "user", content: "Summarize Docker multi-stage builds." }],
  stream: true,
});

for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content || "");
}
```

### PowerShell
```powershell
$headers = @{
    "Authorization" = "Bearer axm_live_YOUR_KEY"
    "Content-Type"  = "application/json"
}
$body = @{
    model    = "axiom/llama3.2"
    messages = @(@{ role = "user"; content = "Hello from PowerShell!" })
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

### VS Code Extensions (Continue / Cline / Roo Code)
In **Continue** (`~/.continue/config.json`):
```json
{
  "models": [
    {
      "title": "AxiomDev Llama 3.2",
      "provider": "openai",
      "model": "axiom/llama3.2",
      "apiBase": "https://api.yourdomain.com/v1",
      "apiKey": "axm_live_YOUR_KEY"
    }
  ]
}
```
In **Cline / Roo Code**: select **OpenAI Compatible**, set Base URL to `https://api.yourdomain.com/v1`, paste your `axm_live_...` API key, and enter your registered Model ID.
