from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Conversation


class ConversationService:
    """Manage persistent AXIS conversation sessions."""

    def create_conversation(
        self,
        db: Session,
        session_id: str,
        title: str | None = None,
    ) -> Conversation:
        """Create and persist a new conversation."""

        conversation = Conversation(
            session_id=session_id,
            title=title,
        )

        db.add(conversation)
        db.commit()
        db.refresh(conversation)

        return conversation

    def get_conversation(
        self,
        db: Session,
        session_id: str,
    ) -> Conversation | None:
        """Retrieve a conversation using its session ID."""

        statement = select(Conversation).where(
            Conversation.session_id == session_id
        )

        return db.scalar(statement)

    def get_or_create_conversation(
        self,
        db: Session,
        session_id: str,
        title: str | None = None,
    ) -> Conversation:
        """Retrieve an existing conversation or create a new one."""

        conversation = self.get_conversation(
            db=db,
            session_id=session_id,
        )

        if conversation is not None:
            return conversation

        return self.create_conversation(
            db=db,
            session_id=session_id,
            title=title,
        )

    def update_conversation_title(
        self,
        db: Session,
        session_id: str,
        title: str,
    ) -> Conversation | None:
        """Update the title of an existing conversation."""

        conversation = self.get_conversation(
            db=db,
            session_id=session_id,
        )

        if conversation is None:
            return None

        conversation.title = title

        db.commit()
        db.refresh(conversation)

        return conversation