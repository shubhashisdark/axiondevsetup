#!/usr/bin/env sh
set -eu

if [ "${RUN_MIGRATIONS_ON_START:-false}" = "true" ]; then
    echo "[axiomdev] Running Alembic database migrations..."
    alembic upgrade head
fi

exec "$@"
