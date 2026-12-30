"""Add persistent LLM usage and workflow node execution events.

Revision ID: a4b9d1c7e325
Revises: f7a2c91e4b30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a4b9d1c7e325"
down_revision: str | Sequence[str] | None = "f7a2c91e4b30"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create isolated monitoring event tables and query indexes."""

    op.create_table(
        "llm_usage_events",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("request_id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=False),
        sa.Column("operation_type", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("error_type", sa.String(length=120), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("cached_content_tokens", sa.Integer(), nullable=True),
        sa.Column("thoughts_tokens", sa.Integer(), nullable=True),
        sa.Column("tool_use_prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("workflow_id", sa.String(length=36), nullable=True),
        sa.Column("thread_id", sa.String(length=120), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "attempt_count > 0",
            name="ck_llm_usage_attempts_positive",
        ),
        sa.CheckConstraint(
            "duration_ms >= 0",
            name="ck_llm_usage_duration_nonnegative",
        ),
        sa.CheckConstraint(
            "completed_at >= started_at",
            name="ck_llm_usage_timestamps_ordered",
        ),
        sa.CheckConstraint(
            "input_tokens IS NULL OR input_tokens >= 0",
            name="ck_llm_usage_input_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "output_tokens IS NULL OR output_tokens >= 0",
            name="ck_llm_usage_output_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "total_tokens IS NULL OR total_tokens >= 0",
            name="ck_llm_usage_total_tokens_nonnegative",
        ),
        sa.PrimaryKeyConstraint("event_id"),
        sa.UniqueConstraint("request_id"),
    )
    op.create_index(
        "ix_llm_usage_created_at",
        "llm_usage_events",
        ["created_at"],
    )
    op.create_index(
        "ix_llm_usage_model_created",
        "llm_usage_events",
        ["model_name", "created_at"],
    )
    op.create_index(
        "ix_llm_usage_operation_created",
        "llm_usage_events",
        ["operation_type", "created_at"],
    )
    op.create_index(
        "ix_llm_usage_workflow_created",
        "llm_usage_events",
        ["workflow_id", "created_at"],
    )

    op.create_table(
        "workflow_node_execution_events",
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("workflow_id", sa.String(length=36), nullable=True),
        sa.Column("thread_id", sa.String(length=120), nullable=True),
        sa.Column("node_name", sa.String(length=64), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_type", sa.String(length=120), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "duration_ms >= 0",
            name="ck_node_execution_duration_nonnegative",
        ),
        sa.CheckConstraint(
            "completed_at >= started_at",
            name="ck_node_execution_timestamps_ordered",
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index(
        "ix_node_execution_created_at",
        "workflow_node_execution_events",
        ["created_at"],
    )
    op.create_index(
        "ix_node_execution_workflow_created",
        "workflow_node_execution_events",
        ["workflow_id", "created_at"],
    )
    op.create_index(
        "ix_node_execution_node_created",
        "workflow_node_execution_events",
        ["node_name", "created_at"],
    )
    op.create_index(
        "ix_node_execution_status_created",
        "workflow_node_execution_events",
        ["status", "created_at"],
    )


def downgrade() -> None:
    """Remove monitoring indexes and event tables."""

    op.drop_index(
        "ix_node_execution_status_created",
        table_name="workflow_node_execution_events",
    )
    op.drop_index(
        "ix_node_execution_node_created",
        table_name="workflow_node_execution_events",
    )
    op.drop_index(
        "ix_node_execution_workflow_created",
        table_name="workflow_node_execution_events",
    )
    op.drop_index(
        "ix_node_execution_created_at",
        table_name="workflow_node_execution_events",
    )
    op.drop_table("workflow_node_execution_events")

    op.drop_index(
        "ix_llm_usage_workflow_created",
        table_name="llm_usage_events",
    )
    op.drop_index(
        "ix_llm_usage_operation_created",
        table_name="llm_usage_events",
    )
    op.drop_index(
        "ix_llm_usage_model_created",
        table_name="llm_usage_events",
    )
    op.drop_index(
        "ix_llm_usage_created_at",
        table_name="llm_usage_events",
    )
    op.drop_table("llm_usage_events")
