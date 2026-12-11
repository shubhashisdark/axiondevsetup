#!/usr/bin/env bash
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-./backups}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
POSTGRES_CONTAINER="${POSTGRES_CONTAINER:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-axiomdev}"
POSTGRES_USER="${POSTGRES_USER:-axiomdev}"

mkdir -p "${BACKUP_DIR}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_FILE="${BACKUP_DIR}/axiomdev_${POSTGRES_DB}_${TIMESTAMP}.sql.gz"

echo "[axiomdev-backup] Creating compressed PostgreSQL dump at ${OUT_FILE}..."
docker compose exec -T "${POSTGRES_CONTAINER}" \
    pg_dump -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" --clean --if-exists --no-owner \
    | gzip -9 > "${OUT_FILE}"

sha256sum "${OUT_FILE}" > "${OUT_FILE}.sha256"

echo "[axiomdev-backup] Pruning backups older than ${RETENTION_DAYS} days..."
find "${BACKUP_DIR}" -type f -name "axiomdev_*.sql.gz*" -mtime +"${RETENTION_DAYS}" -delete

echo "[axiomdev-backup] Backup complete: ${OUT_FILE}"
