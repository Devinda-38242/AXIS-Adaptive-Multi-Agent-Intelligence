from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Conversation, Message, User
from app.db.session import get_db
from app.schemas.auth import (
    ConversationHistoryResponse,
    ConversationMessage,
    ConversationSummary,
)
from app.security.auth import get_current_user

router = APIRouter()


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
