from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class WorkflowExecution(Base):
    """
    Durable execution metadata for an AXIS LangGraph workflow.

    Separated deliberately from:
    - LangGraph internal checkpoint tables (state snapshots & resume cursor)
    - Conversation/message/memory tables (chat persistence)
    """

    __tablename__ = "workflow_executions"

    workflow_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    thread_id: Mapped[str] = mapped_column(
        String(120),
        unique=True,
        index=True,
        nullable=False,
    )

    user_id: Mapped[str] = mapped_column(
        String(100),
        index=True,
        nullable=False,
    )

    session_id: Mapped[str | None] = mapped_column(
        String(100),
        index=True,
        nullable=True,
    )

    conversation_id: Mapped[str | None] = mapped_column(
        String(36),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        index=True,
        default="PENDING",
        nullable=False,
    )

    current_stage: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    failed_node: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    retry_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    max_retries: Mapped[int] = mapped_column(
        Integer,
        default=3,
        nullable=False,
    )

    recovery_attempts: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    last_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    last_error_type: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
    )

    idempotency_key: Mapped[str | None] = mapped_column(
        String(128),
        index=True,
        nullable=True,
    )

    # Original sanitized workflow input persisted for safe recovery when no checkpoint exists.
    original_input: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True,
    )

    # Structured transition and node execution history.
    execution_history: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
    )

    # Idempotency flags for post-workflow side effects.
    user_message_persisted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    assistant_message_persisted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    memory_extracted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    final_response: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    # Lease / heartbeat timestamps for stale RUNNING detection.
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
