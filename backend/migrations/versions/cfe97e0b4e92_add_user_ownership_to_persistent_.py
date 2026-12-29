
"""Add user ownership to persistent memories.

Revision ID: cfe97e0b4e92
Revises: 066a948a2e36
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "cfe97e0b4e92"
down_revision: Union[str, Sequence[str], None] = "066a948a2e36"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add user ownership while preserving existing memory records."""

    # 1. Add user_id temporarily as nullable.
    op.add_column(
        "memories",
        sa.Column("user_id", sa.String(length=100), nullable=True),
    )

    # 2. Preserve legacy records under isolated identifiers.
    # These are not authenticated user identities.
    op.execute(
        """
        UPDATE memories
        SET user_id = 'legacy-session:' || session_id
        WHERE user_id IS NULL
        """
    )

    # 3. Enforce user_id as NOT NULL.
    op.alter_column(
        "memories",
        "user_id",
        existing_type=sa.String(length=100),
        nullable=False,
    )

    # 4. Allow memories to exist independently of sessions.
    op.alter_column(
        "memories",
        "session_id",
        existing_type=sa.VARCHAR(length=100),
        nullable=True,
    )

    # 5. Index user ownership for efficient retrieval.
    op.create_index(
        op.f("ix_memories_user_id"),
        "memories",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    """Reverse the user ownership schema changes."""

    op.drop_index(
        op.f("ix_memories_user_id"),
        table_name="memories",
    )

    # Restore the old NOT NULL constraint safely.
    op.execute(
        """
        UPDATE memories
        SET session_id = 'legacy-session'
        WHERE session_id IS NULL
        """
    )

    op.alter_column(
        "memories",
        "session_id",
        existing_type=sa.VARCHAR(length=100),
        nullable=False,
    )

    op.drop_column("memories", "user_id")
