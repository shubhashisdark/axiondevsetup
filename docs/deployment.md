# Deployment, Operations, Backup & Recovery

## Ubuntu Server + Docker Compose Deployment

### 1. Prepare Environment
```bash
cp .env.example .env
# Edit .env: set APP_ENV=production, strong JWT_SECRET_KEY, API_KEY_PEPPER,
# METRICS_AUTH_TOKEN, POSTGRES_PASSWORD, and explicit APP_CORS_ORIGINS.
```

Create the Prometheus bearer token file matching `METRICS_AUTH_TOKEN`:
```bash
printf "%s" "$METRICS_AUTH_TOKEN" > infrastructure/prometheus/metrics_token
chmod 600 infrastructure/prometheus/metrics_token
```

### 2. Start Services

- **Mode A — Local Dev using Host Ollama (CPU or host GPU):**
  ```bash
  docker compose up -d --build
  ```
- **Mode B — Bundled Ollama with NVIDIA GPU (`nvidia-container-toolkit`):**
  ```bash
  docker compose -f docker-compose.yml -f infrastructure/docker/docker-compose.gpu.yml \
    --profile bundled-ollama up -d --build
  ```
- **Mode C — Public HTTPS Ingress via Nginx or Cloudflare Tunnel:**
  ```bash
  # Nginx TLS (place fullchain.pem & privkey.pem in infrastructure/nginx/certs/):
  docker compose --profile ingress up -d

  # Or Cloudflare Tunnel (set CLOUDFLARE_TUNNEL_TOKEN in .env):
  docker compose --profile tunnel up -d
  ```

### 3. Bootstrap Superadmin & Register Models
```bash
docker compose exec -e AXIOMDEV_ADMIN_EMAIL=admin@yourdomain.com \
  -e AXIOMDEV_ADMIN_PASSWORD="ReplaceWithStrongPassword!2026" \
  api python scripts/bootstrap_admin.py
```

Log in as superadmin via `POST /api/v1/auth/login`, register your Ollama/vLLM provider via `POST /api/v1/admin/providers`, and run `POST /api/v1/admin/providers/{id}/discover`.

---

## Backup & Restore Runbook

### Automated Backup
```bash
chmod +x scripts/backup_postgres.sh scripts/restore_postgres.sh
./scripts/backup_postgres.sh
```
This creates a gzipped SQL dump + `.sha256` checksum in `./backups/` and prunes files older than `RETENTION_DAYS` (default 14). Schedule daily via host cron or systemd timer.

### Verified Restore
```bash
CONFIRM_RESTORE=YES ./scripts/restore_postgres.sh ./backups/axiomdev_axiomdev_YYYYMMDDTHHMMSSZ.sql.gz
```
The restore script verifies SHA-256 integrity, refuses to run without explicit `CONFIRM_RESTORE=YES`, restores the database with `ON_ERROR_STOP=1`, and runs `alembic upgrade head` to verify schema alignment.

---

## Network Exposure Checklist
- PostgreSQL (`5432`), Redis (`6379`), Ollama (`11434`), and vLLM run exclusively on the Docker `internal` bridge with **no public host ports**.
- Prometheus (`127.0.0.1:9090`) and Grafana (`127.0.0.1:3001`) bind only to loopback.
- Nginx blocks `location = /metrics` with HTTP `403`.
