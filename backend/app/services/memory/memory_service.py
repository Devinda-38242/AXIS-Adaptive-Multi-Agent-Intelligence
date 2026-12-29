
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Conversation, Memory


class MemoryService:
    """Manage long-term persistent memories for AXIS users."""

    VALID_MEMORY_TYPES = {
        "general",
        "preference",
        "context",
        "fact",
        "instruction",
    }

    def save_memory(
        self,
        db: Session,
        user_id: str,
        content: str,
        memory_type: str = "general",
        session_id: str | None = None,
        conversation_id: str | None = None,
    ) -> Memory:
        """Store a new long-term memory for a user."""

        content = content.strip()

        if not content:
            raise ValueError("Memory content cannot be empty.")

        if not user_id.strip():
            raise ValueError("User ID cannot be empty.")

        if memory_type not in self.VALID_MEMORY_TYPES:
            raise ValueError(f"Invalid memory type: {memory_type}")

        if conversation_id is not None:
            conversation_statement = select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.session_id == session_id,
            )

            conversation = db.scalar(conversation_statement)

            if conversation is None:
                raise ValueError(
                    "Conversation does not belong to the specified session."
                )

        memory = Memory(
            user_id=user_id,
            session_id=session_id,
            conversation_id=conversation_id,
            content=content,
            memory_type=memory_type,
        )

        db.add(memory)
        db.commit()
        db.refresh(memory)

        return memory

    def get_memories(
        self,
        db: Session,
        user_id: str,
        memory_type: str | None = None,
        limit: int | None = None,
    ) -> list[Memory]:
        """Retrieve long-term memories belonging to a user."""

        if not user_id.strip():
            raise ValueError("User ID cannot be empty.")

        statement = select(Memory).where(
            Memory.user_id == user_id
        )

        if memory_type is not None:
            if memory_type not in self.VALID_MEMORY_TYPES:
                raise ValueError(f"Invalid memory type: {memory_type}")

            statement = statement.where(
                Memory.memory_type == memory_type
            )

        statement = statement.order_by(
            Memory.created_at.desc(),
            Memory.id.desc(),
        )

        if limit is not None:
            if limit <= 0:
                raise ValueError("Limit must be greater than zero.")

            statement = statement.limit(limit)

        return list(db.scalars(statement).all())

    def update_memory(
        self,
        db: Session,
        memory_id: str,
        user_id: str,
        content: str,
    ) -> Memory | None:
        """Update a memory belonging to a user."""

        content = content.strip()

        if not content:
            raise ValueError("Memory content cannot be empty.")

        statement = select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == user_id,
        )

        memory = db.scalar(statement)

        if memory is None:
            return None

        memory.content = content

        db.commit()
        db.refresh(memory)

        return memory

    def delete_memory(
        self,
        db: Session,
        memory_id: str,
        user_id: str,
    ) -> bool:
        """Delete a memory belonging to a user."""

        statement = select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == user_id,
        )

        memory = db.scalar(statement)

        if memory is None:
            return False

        db.delete(memory)
        db.commit()

        return True
