"""Create workflow_executions metadata table for Phase 04.4 recovery and retries.

Revision ID: f7a2c91e4b30
Revises: cfe97e0b4e92
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "f7a2c91e4b30"
down_revision: Union[str, Sequence[str], None] = "cfe97e0b4e92"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create workflow_executions table and indexes (separate from LangGraph checkpoints)."""

    op.create_table(
        "workflow_executions",
        sa.Column("workflow_id", sa.String(length=36), nullable=False),
        sa.Column("thread_id", sa.String(length=120), nullable=False),
        sa.Column("user_id", sa.String(length=100), nullable=False),
        sa.Column("session_id", sa.String(length=100), nullable=True),
        sa.Column("conversation_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("current_stage", sa.String(length=64), nullable=True),
        sa.Column("failed_node", sa.String(length=64), nullable=True),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_retries", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("recovery_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("last_error_type", sa.String(length=120), nullable=True),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("original_input", sa.JSON(), nullable=True),
        sa.Column("execution_history", sa.JSON(), nullable=False),
        sa.Column("user_message_persisted", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("assistant_message_persisted", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("memory_extracted", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("final_response", sa.Text(), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("workflow_id"),
    )

    op.create_index(
        op.f("ix_workflow_executions_thread_id"),
        "workflow_executions",
        ["thread_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_workflow_executions_user_id"),
        "workflow_executions",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_workflow_executions_session_id"),
        "workflow_executions",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_workflow_executions_status"),
        "workflow_executions",
        ["status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_workflow_executions_idempotency_key"),
        "workflow_executions",
        ["idempotency_key"],
        unique=False,
    )
    op.create_index(
        op.f("ix_workflow_executions_lease_expires_at"),
        "workflow_executions",
        ["lease_expires_at"],
        unique=False,
    )


def downgrade() -> None:
    """Drop workflow_executions table and its indexes."""

    op.drop_index(op.f("ix_workflow_executions_lease_expires_at"), table_name="workflow_executions")
    op.drop_index(op.f("ix_workflow_executions_idempotency_key"), table_name="workflow_executions")
    op.drop_index(op.f("ix_workflow_executions_status"), table_name="workflow_executions")
    op.drop_index(op.f("ix_workflow_executions_session_id"), table_name="workflow_executions")
    op.drop_index(op.f("ix_workflow_executions_user_id"), table_name="workflow_executions")
    op.drop_index(op.f("ix_workflow_executions_thread_id"), table_name="workflow_executions")
    op.drop_table("workflow_executions")
