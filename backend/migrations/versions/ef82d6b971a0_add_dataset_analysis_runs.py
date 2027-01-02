"""Add persisted dataset intelligence runs."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "ef82d6b971a0"
down_revision: str | Sequence[str] | None = "d8e6a0f2b741"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "dataset_analysis_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("workflow_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("execution_mode", sa.String(length=24), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error_code", sa.String(length=120), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["auth_users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_dataset_analysis_owner_created",
        "dataset_analysis_runs",
        ["user_id", "created_at"],
    )
    op.create_index(
        "ix_dataset_analysis_dataset_created",
        "dataset_analysis_runs",
        ["dataset_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_dataset_analysis_dataset_created", table_name="dataset_analysis_runs")
    op.drop_index("ix_dataset_analysis_owner_created", table_name="dataset_analysis_runs")
    op.drop_table("dataset_analysis_runs")
