from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Message


class MessageService:
    """Manage persistent messages within AXIS conversations."""

    VALID_ROLES = {"user", "assistant", "system"}

    def save_message(
        self,
        db: Session,
        conversation_id: str,
        role: str,
        content: str,
    ) -> Message:
        """Save a new message to a conversation."""

        if role not in self.VALID_ROLES:
            raise ValueError(f"Invalid message role: {role}")

        if not content.strip():
            raise ValueError("Message content cannot be empty.")

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )

        db.add(message)
        db.commit()
        db.refresh(message)

        return message

    def get_conversation_messages(
        self,
        db: Session,
        conversation_id: str,
        limit: int | None = None,
    ) -> list[Message]:
        """Retrieve messages in chronological order."""

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
        )

        if limit is not None:
            if limit <= 0:
                raise ValueError("Limit must be greater than zero.")

            statement = statement.limit(limit)

        return list(db.scalars(statement).all())

    def get_recent_messages(
        self,
        db: Session,
        conversation_id: str,
        limit: int = 10,
    ) -> list[Message]:
        """Retrieve the most recent messages in chronological order."""

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        statement = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )

        messages = list(db.scalars(statement).all())

        return list(reversed(messages))