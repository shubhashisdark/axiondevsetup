"""Phase 3 database schema, ORM relationships, constraints, and Alembic migration tests."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.security import generate_api_key, hash_password
from app.database.base import Base
from app.database.models import (
    ApiKey,
    ApiKeyPermission,
    Organization,
    OrganizationMember,
    OrgRole,
    Project,
    User,
)
from app.database.session import DatabaseManager

pytestmark = pytest.mark.unit

REQUIRED_TABLES = {
    "users",
    "refresh_tokens",
    "organizations",
    "organization_members",
    "organization_invitations",
    "projects",
    "api_keys",
    "api_key_permissions",
    "models",
    "model_aliases",
    "model_providers",
    "model_deployments",
    "requests",
    "usage_records",
    "quotas",
    "subscriptions",
    "plans",
    "pricing_rules",
    "invoices",
    "payments",
    "credits",
    "jobs",
    "audit_logs",
    "system_events",
}


def test_all_required_tables_registered_in_metadata() -> None:
    registered = set(Base.metadata.tables.keys())
    missing = REQUIRED_TABLES - registered
    assert not missing, f"Missing required tables: {missing}"


def test_alembic_upgrade_downgrade_upgrade_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    alembic_cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")

    import sqlite3

    with sqlite3.connect(db_file) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        tables = {row[0] for row in rows}
    assert REQUIRED_TABLES.issubset(tables)


async def test_database_manager_crud_constraints_and_health(test_settings: Settings) -> None:
    db = DatabaseManager(test_settings)
    try:
        async with db.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            table_names = await conn.run_sync(
                lambda sync_conn: set(inspect(sync_conn).get_table_names())
            )
        assert REQUIRED_TABLES.issubset(table_names)

        healthy, detail = await db.health_check()
        assert healthy is True
        assert detail == "connected"

        # Verify user -> organization -> project -> api_key -> permissions roundtrip
        async for session in db.session():
            user = User(
                email="founder@axiomdev.io",
                password_hash=hash_password("SecurePass!2026"),
                full_name="Founder",
            )
            session.add(user)
            await session.flush()

            org = Organization(name="Axiom Core", slug="axiom-core", owner_id=user.id)
            session.add(org)
            await session.flush()

            member = OrganizationMember(
                organization_id=org.id, user_id=user.id, role=OrgRole.OWNER.value
            )
            project = Project(organization_id=org.id, name="Default", slug="default")
            session.add_all([member, project])
            await session.flush()

            generated = generate_api_key(pepper=test_settings.api_key_pepper)
            key = ApiKey(
                user_id=user.id,
                organization_id=org.id,
                project_id=project.id,
                name="Primary Key",
                key_prefix=generated.key_prefix,
                key_hash=generated.key_hash,
            )
            session.add(key)
            await session.flush()

            perm = ApiKeyPermission(api_key_id=key.id, scope="inference:chat", resource_id="*")
            session.add(perm)
            await session.flush()

        # Verify unique email constraint is enforced by DB
        with pytest.raises(IntegrityError):
            async for session in db.session():
                dup = User(
                    id=uuid4(),
                    email="founder@axiomdev.io",
                    password_hash=hash_password("AnotherPass!2026"),
                )
                session.add(dup)
                await session.flush()

        # Verify SQLite FK check works
        async with db.engine.connect() as conn:
            fk_enabled = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
            assert fk_enabled == 1
    finally:
        await db.dispose()
