"""Persisted, privacy-minimal usage metadata for logical Gemini requests."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class LLMUsageEvent(Base):
    """One event per logical LLM request; retries are captured in attempt_count."""

    __tablename__ = "llm_usage_events"
    __table_args__ = (
        CheckConstraint("attempt_count > 0", name="ck_llm_usage_attempts_positive"),
        CheckConstraint(
            "duration_ms >= 0",
            name="ck_llm_usage_duration_nonnegative",
        ),
        CheckConstraint(
            "completed_at >= started_at",
            name="ck_llm_usage_timestamps_ordered",
        ),
        CheckConstraint(
            "input_tokens IS NULL OR input_tokens >= 0",
            name="ck_llm_usage_input_tokens_nonnegative",
        ),
        CheckConstraint(
            "output_tokens IS NULL OR output_tokens >= 0",
            name="ck_llm_usage_output_tokens_nonnegative",
        ),
        CheckConstraint(
            "total_tokens IS NULL OR total_tokens >= 0",
            name="ck_llm_usage_total_tokens_nonnegative",
        ),
        Index("ix_llm_usage_created_at", "created_at"),
        Index("ix_llm_usage_model_created", "model_name", "created_at"),
        Index("ix_llm_usage_operation_created", "operation_type", "created_at"),
        Index("ix_llm_usage_workflow_created", "workflow_id", "created_at"),
    )

    event_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    request_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        nullable=False,
    )
    model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    operation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False)
    success: Mapped[bool] = mapped_column(nullable=False)
    error_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cached_content_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    thoughts_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tool_use_prompt_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    workflow_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    thread_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
