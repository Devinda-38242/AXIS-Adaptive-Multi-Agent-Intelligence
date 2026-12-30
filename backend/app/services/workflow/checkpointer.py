"""Lifecycle management for durable LangGraph PostgreSQL checkpointing."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.core.config import settings
from app.core.logging import get_logger
from app.services.workflow.exceptions import CheckpointUnavailableError

logger = get_logger(__name__)


class AsyncCompatiblePostgresSaver(PostgresSaver):
    """
    PostgresSaver subclass providing async LangGraph checkpoint methods via
    asyncio.to_thread so durable PostgreSQL checkpointing works seamlessly
    on Windows ProactorEventLoop as well as Linux and macOS.
    """

    async def aget_tuple(self, config: Any) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: Any,
        *,
        filter: dict[str, Any] | None = None,
        before: Any = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(
                self.list(
                    config,
                    filter=filter,
                    before=before,
                    limit=limit,
                )
            )
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: Any,
        checkpoint: Any,
        metadata: Any,
        new_versions: Any,
    ) -> Any:
        return await asyncio.to_thread(
            self.put,
            config,
            checkpoint,
            metadata,
            new_versions,
        )

    async def aput_writes(
        self,
        config: Any,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(
            self.put_writes,
            config,
            writes,
            task_id,
            task_path,
        )

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


def sqlalchemy_url_to_psycopg_conninfo(database_url: str) -> str:
    """Convert a SQLAlchemy psycopg URL into a libpq/psycopg connection string."""

    if database_url.startswith("postgresql+psycopg://"):
        return database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    if database_url.startswith("postgresql+psycopg2://"):
        return database_url.replace("postgresql+psycopg2://", "postgresql://", 1)
    return database_url


class CheckpointManager:
    """
    Manage the lifecycle of the PostgreSQL-backed LangGraph checkpointer.

    Uses synchronous psycopg_pool.ConnectionPool with PostgresSaver because
    psycopg's async pool does not support Windows ProactorEventLoop, while
    PostgresSaver natively implements LangGraph's async checkpoint interface
    across Windows, Linux, and macOS.
    """

    def __init__(self, database_url: str | None = None) -> None:
        self._database_url = database_url or settings.DATABASE_URL
        self._pool: ConnectionPool | None = None
        self._checkpointer: PostgresSaver | None = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized and self._checkpointer is not None

    def initialize(self) -> PostgresSaver:
        """Open the connection pool, ensure checkpoint tables exist, and return saver."""

        if self._initialized and self._checkpointer is not None:
            return self._checkpointer

        conninfo = sqlalchemy_url_to_psycopg_conninfo(self._database_url)
        pool: ConnectionPool | None = None

        try:
            pool = ConnectionPool(
                conninfo=conninfo,
                min_size=1,
                max_size=10,
                timeout=10.0,
                kwargs={"autocommit": True, "prepare_threshold": 0},
                open=False,
            )
            pool.open(wait=True, timeout=10.0)

            saver = AsyncCompatiblePostgresSaver(pool)
            saver.setup()

            self._pool = pool
            self._checkpointer = saver
            self._initialized = True
            logger.info("PostgreSQL workflow checkpointer initialized successfully.")
            return saver

        except Exception as exc:
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            self._pool = None
            self._checkpointer = None
            self._initialized = False
            logger.error(
                "Failed to initialize PostgreSQL checkpointer (error_type=%s).",
                type(exc).__name__,
            )
            raise CheckpointUnavailableError(
                "Durable workflow checkpoint storage is unavailable."
            ) from exc

    def get_checkpointer(self) -> BaseCheckpointSaver:
        """Return the active checkpointer or raise CheckpointUnavailableError."""

        if not settings.WORKFLOW_CHECKPOINT_ENABLED:
            raise CheckpointUnavailableError("Workflow checkpointing is disabled.")

        if self._checkpointer is None:
            return self.initialize()

        return self._checkpointer

    def close(self) -> None:
        """Close the underlying PostgreSQL connection pool safely."""

        if self._pool is not None:
            try:
                self._pool.close()
                logger.info("PostgreSQL workflow checkpointer pool closed.")
            except Exception as exc:
                logger.warning(
                    "Error closing checkpointer pool (error_type=%s).",
                    type(exc).__name__,
                )
            finally:
                self._pool = None
                self._checkpointer = None
                self._initialized = False


_checkpoint_manager = CheckpointManager()


def get_checkpoint_manager() -> CheckpointManager:
    """Return the shared application CheckpointManager."""

    return _checkpoint_manager


def create_postgres_checkpointer(database_url: str | None = None) -> tuple[ConnectionPool, PostgresSaver]:
    """
    Create an independent PostgresSaver + ConnectionPool pair (useful for tests
    and simulated restart checks). Caller is responsible for closing the pool.
    """

    conninfo = sqlalchemy_url_to_psycopg_conninfo(database_url or settings.DATABASE_URL)
    pool = ConnectionPool(
        conninfo=conninfo,
        min_size=1,
        max_size=5,
        timeout=10.0,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    pool.open(wait=True, timeout=10.0)
    saver = AsyncCompatiblePostgresSaver(pool)
    saver.setup()
    return pool, saver
