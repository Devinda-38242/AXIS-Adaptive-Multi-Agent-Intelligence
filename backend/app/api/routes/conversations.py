from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.models import Conversation, Message, User
from app.db.session import get_db
from app.schemas.auth import (
    ConversationHistoryResponse,
    ConversationMessage,
    ConversationSummary,
)
from app.security.auth import get_current_user, require_csrf
from app.services.memory import ConversationService

router = APIRouter()
conversation_service = ConversationService()
logger = get_logger(__name__)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_csrf)],
)
def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
) -> Response:
    try:
        deleted = conversation_service.delete_conversation(
            db,
            conversation_id=conversation_id,
            user_id=user.id,
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Conversation deletion failed (error_type=%s).",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is temporarily unavailable.",
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
) -> list[ConversationSummary]:
    rows = db.scalars(
        select(Conversation)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(100)
    ).all()
    return [
        ConversationSummary(
            id=row.id,
            session_id=row.session_id,
            title=row.title,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )
        for row in rows
    ]


@router.get(
    "/conversations/{session_id}/messages",
    response_model=ConversationHistoryResponse,
)
async def get_conversation_messages(
    session_id: str,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
    limit: int = Query(default=100, ge=1, le=500),
) -> ConversationHistoryResponse:
    conversation = db.scalar(
        select(Conversation).where(
            Conversation.session_id == session_id,
            Conversation.user_id == user.id,
        )
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    rows = list(
        db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        ).all()
    )
    rows.reverse()
    return ConversationHistoryResponse(
        session_id=conversation.session_id,
        messages=[
            ConversationMessage(
                id=row.id,
                role=row.role,
                content=row.content,
                created_at=row.created_at,
            )
            for row in rows
        ],
    )
