"""Add nullable owner identifiers to conversations.

Revision ID: bd71c8a4e209
Revises: a4b9d1c7e325
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "bd71c8a4e209"
down_revision: str | Sequence[str] | None = "a4b9d1c7e325"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add ownership while leaving historical conversations unassigned."""

    op.add_column(
        "conversations",
        sa.Column("user_id", sa.String(length=100), nullable=True),
    )
    op.create_index(
        op.f("ix_conversations_user_id"),
        "conversations",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    """Remove conversation ownership metadata."""

    op.drop_index(
        op.f("ix_conversations_user_id"),
        table_name="conversations",
    )
    op.drop_column("conversations", "user_id")
