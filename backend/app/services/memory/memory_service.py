from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Conversation, Memory


class MemoryService:
    """Manage long-term persistent memories for AXIS sessions."""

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
        session_id: str,
        content: str,
        memory_type: str = "general",
        conversation_id: str | None = None,
    ) -> Memory:
        """Store a new long-term memory."""

        if not content.strip():
            raise ValueError("Memory content cannot be empty.")

        if memory_type not in self.VALID_MEMORY_TYPES:
            raise ValueError(
                f"Invalid memory type: {memory_type}"
            )

        # Verify that the conversation belongs to this session.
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
        session_id: str,
        memory_type: str | None = None,
        limit: int | None = None,
    ) -> list[Memory]:
        """Retrieve persistent memories for a session."""

        statement = select(Memory).where(
            Memory.session_id == session_id
        )

        if memory_type is not None:
            if memory_type not in self.VALID_MEMORY_TYPES:
                raise ValueError(
                    f"Invalid memory type: {memory_type}"
                )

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
        session_id: str,
        content: str,
    ) -> Memory | None:
        """Update an existing memory belonging to a session."""

        if not content.strip():
            raise ValueError("Memory content cannot be empty.")

        statement = select(Memory).where(
            Memory.id == memory_id,
            Memory.session_id == session_id,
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
        session_id: str,
    ) -> bool:
        """Delete a memory belonging to a session."""

        statement = select(Memory).where(
            Memory.id == memory_id,
            Memory.session_id == session_id,
        )

        memory = db.scalar(statement)

        if memory is None:
            return False

        db.delete(memory)
        db.commit()

        return True