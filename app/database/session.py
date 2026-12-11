"""Async SQLAlchemy engine management, session factory, and FastAPI dependency."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from fastapi import Request
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.core.config import Settings


class DatabaseManager:
    """Lifecycle-managed async SQLAlchemy engine and session factory."""

    def __init__(self, settings: Settings) -> None:
        self._url = settings.database_url
        engine_kwargs: dict[str, Any] = {
            "echo": settings.database_echo,
            "future": True,
        }
        if self._url.startswith("sqlite+aiosqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in self._url:
                engine_kwargs["poolclass"] = StaticPool
        else:
            engine_kwargs["pool_size"] = settings.database_pool_size
            engine_kwargs["max_overflow"] = settings.database_max_overflow
            engine_kwargs["pool_pre_ping"] = True

        self.engine: AsyncEngine = create_async_engine(self._url, **engine_kwargs)

        if self._url.startswith("sqlite+aiosqlite"):

            @event.listens_for(self.engine.sync_engine, "connect")
            def _enable_sqlite_fks(dbapi_connection: Any, _connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a transactional AsyncSession."""
        async with self.session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def health_check(self) -> tuple[bool, str]:
        """Verify database connectivity with a lightweight query."""
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True, "connected"
        except Exception as exc:  # noqa: BLE001
            return False, f"database_unavailable:{type(exc).__name__}"

    async def dispose(self) -> None:
        """Close pooled database connections gracefully."""
        await self.engine.dispose()


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency returning a request-scoped AsyncSession."""
    db_manager: DatabaseManager = request.app.state.db
    async for session in db_manager.session():
        yield session
