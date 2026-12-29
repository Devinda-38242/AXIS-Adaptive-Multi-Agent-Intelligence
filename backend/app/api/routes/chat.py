
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agentic.graph import build_axis_graph
from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.memory import (
    ConversationService,
    MessageService,
    MemoryService,
    MemoryExtractionService,
)


router = APIRouter()
logger = get_logger(__name__)

conversation_service = ConversationService()
message_service = MessageService()
memory_service = MemoryService()
memory_extraction_service = MemoryExtractionService(
    memory_service=memory_service,
)


@router.post("/chat", response_model=ChatResponse)
async def chat_with_axis(
    request: ChatRequest,
    db: Session = Depends(get_db),
):
    """
    Process a user message using the AXIS LangGraph workflow
    and persist conversation history and user-based memories.
    """

    session_id = request.session_id or str(uuid4())
    user_id = request.user_id

    try:
        # 1. Retrieve or create the conversation.
        conversation = conversation_service.get_or_create_conversation(
            db=db,
            session_id=session_id,
        )

        # 2. Retrieve previous conversation messages.
        previous_messages = message_service.get_recent_messages(
            db=db,
            conversation_id=conversation.id,
            limit=10,
        )

        conversation_history = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in previous_messages
        ]

        # 3. Retrieve long-term memories across all sessions
        # belonging to this user.
        stored_memories = memory_service.get_memories(
            db=db,
            user_id=user_id,
            limit=10,
        )

        relevant_memories = [
            {
                "memory_type": memory.memory_type,
                "content": memory.content,
            }
            for memory in stored_memories
        ]

        # 4. Persist the incoming user message.
        message_service.save_message(
            db=db,
            conversation_id=conversation.id,
            role="user",
            content=request.message,
        )

        # 5. Prepare the initial LangGraph state.
        initial_state = {
            "user_request": request.message,
            "user_id": user_id,
            "session_id": session_id,
            "conversation_history": conversation_history,
            "relevant_memories": relevant_memories,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        # 6. Execute the AXIS workflow.
        graph = build_axis_graph()
        result = await graph.ainvoke(initial_state)

        response = result.get("final_response")

        if not isinstance(response, str) or not response.strip():
            raise RuntimeError(
                "AXIS workflow did not produce a valid response."
            )

        # 7. Persist the assistant response.
        message_service.save_message(
            db=db,
            conversation_id=conversation.id,
            role="assistant",
            content=response,
        )

        # 8. Automatically evaluate, validate, deduplicate, and store
        # durable user memories without disrupting the chat response.
        try:
            await memory_extraction_service.extract_and_store(
                db=db,
                user_id=user_id,
                user_message=request.message,
                assistant_response=response,
                conversation_history=conversation_history,
                session_id=session_id,
                conversation_id=conversation.id,
            )
        except Exception:
            logger.exception(
                "Unexpected error during automatic memory extraction "
                "(user_id=%s, session_id=%s).",
                user_id,
                session_id,
            )

        # 9. Return the response and identifiers.
        return ChatResponse(
            response=response,
            model=settings.GEMINI_MODEL,
            status="success",
            session_id=session_id,
            user_id=user_id,
        )

    except ValueError as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail=(
                "AXIS is temporarily unavailable. "
                "Please try again."
            ),
        ) from error

    except SQLAlchemyError as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Conversation storage is temporarily unavailable.",
        ) from error
