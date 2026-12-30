"""Persisted timing and outcome metadata for one LangGraph node invocation."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    Index,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class WorkflowNodeExecutionEvent(Base):
    """One record for each actual node invocation, including retry attempts."""

    __tablename__ = "workflow_node_execution_events"
    __table_args__ = (
        CheckConstraint(
            "duration_ms >= 0",
            name="ck_node_execution_duration_nonnegative",
        ),
        CheckConstraint(
            "completed_at >= started_at",
            name="ck_node_execution_timestamps_ordered",
        ),
        Index("ix_node_execution_created_at", "created_at"),
        Index("ix_node_execution_workflow_created", "workflow_id", "created_at"),
        Index("ix_node_execution_node_created", "node_name", "created_at"),
        Index("ix_node_execution_status_created", "status", "created_at"),
    )

    event_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    workflow_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    thread_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    node_name: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    error_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
