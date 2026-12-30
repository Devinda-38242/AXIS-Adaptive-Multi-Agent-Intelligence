from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Conversation


class ConversationOwnershipError(Exception):
    """Raised when a session is not owned by the requested client identifier."""


class ConversationService:
    """Manage persistent AXIS conversation sessions."""

    def create_conversation(
        self,
        db: Session,
        session_id: str,
        title: str | None = None,
        user_id: str | None = None,
    ) -> Conversation:
        """Create and persist a new conversation."""

        conversation = Conversation(
            session_id=session_id,
            title=title,
            user_id=self._normalize_user_id(user_id),
        )

        db.add(conversation)
        db.commit()
        db.refresh(conversation)

        return conversation

    def get_conversation(
        self,
        db: Session,
        session_id: str,
        user_id: str | None = None,
    ) -> Conversation | None:
        """Retrieve a conversation, optionally enforcing its client-supplied owner."""

        statement = select(Conversation).where(
            Conversation.session_id == session_id
        )

        conversation = db.scalar(statement)
        if conversation is not None:
            requested_owner = self._normalize_user_id(user_id)
            if conversation.user_id != requested_owner:
                raise ConversationOwnershipError(
                    "Conversation is unavailable for this owner."
                )

        return conversation

    def get_or_create_conversation(
        self,
        db: Session,
        session_id: str,
        title: str | None = None,
        user_id: str | None = None,
    ) -> Conversation:
        """Retrieve an existing conversation or create a new one."""

        conversation = self.get_conversation(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )

        if conversation is not None:
            return conversation

        try:
            return self.create_conversation(
                db=db,
                session_id=session_id,
                title=title,
                user_id=user_id,
            )
        except IntegrityError:
            # Another request may have inserted this unique session after lookup.
            db.rollback()
            conversation = self.get_conversation(
                db=db,
                session_id=session_id,
                user_id=user_id,
            )
            if conversation is None:
                raise
            return conversation

    def update_conversation_title(
        self,
        db: Session,
        session_id: str,
        title: str,
        user_id: str | None = None,
    ) -> Conversation | None:
        """Update the title of an existing conversation."""

        conversation = self.get_conversation(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )

        if conversation is None:
            return None

        conversation.title = title

        db.commit()
        db.refresh(conversation)

        return conversation

    @staticmethod
    def _normalize_user_id(user_id: str | None) -> str | None:
        if user_id is None:
            return None
        normalized = user_id.strip()
        if not normalized:
            raise ValueError("user_id cannot be empty.")
        return normalized