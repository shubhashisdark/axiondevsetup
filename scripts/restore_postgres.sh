#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <path-to-backup.sql.gz>"
    exit 1
fi

BACKUP_FILE="$1"
POSTGRES_CONTAINER="${POSTGRES_CONTAINER:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-axiomdev}"
POSTGRES_USER="${POSTGRES_USER:-axiomdev}"

if [ ! -f "${BACKUP_FILE}" ]; then
    echo "Backup file not found: ${BACKUP_FILE}"
    exit 1
fi

if [ -f "${BACKUP_FILE}.sha256" ]; then
    echo "[axiomdev-restore] Verifying SHA-256 checksum..."
    sha256sum -c "${BACKUP_FILE}.sha256"
fi

if [ "${CONFIRM_RESTORE:-}" != "YES" ]; then
    echo "Refusing destructive restore without CONFIRM_RESTORE=YES."
    echo "Run: CONFIRM_RESTORE=YES $0 ${BACKUP_FILE}"
    exit 1
fi

echo "[axiomdev-restore] Restoring ${BACKUP_FILE} into ${POSTGRES_DB}..."
gunzip -c "${BACKUP_FILE}" | docker compose exec -T "${POSTGRES_CONTAINER}" \
    psql -v ON_ERROR_STOP=1 -U "${POSTGRES_USER}" -d "${POSTGRES_DB}"

echo "[axiomdev-restore] Running alembic upgrade head to verify schema state..."
docker compose run --rm --no-deps api alembic upgrade head
echo "[axiomdev-restore] Restore verified and complete."
