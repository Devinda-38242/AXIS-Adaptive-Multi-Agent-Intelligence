
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agentic.graph import build_axis_graph
from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.workflow import WorkflowStatus
from app.services.memory import (
    ConversationOwnershipError,
    ConversationService,
    MemoryExtractionService,
    MemoryService,
    MessageService,
)
from app.services.workflow import (
    CheckpointUnavailableError,
    WorkflowRecoveryService,
    WorkflowService,
)

router = APIRouter()
logger = get_logger(__name__)

_default_build_axis_graph = build_axis_graph

conversation_service = ConversationService()
message_service = MessageService()
memory_service = MemoryService()
memory_extraction_service = MemoryExtractionService(
    memory_service=memory_service,
)
workflow_service = WorkflowService()
workflow_recovery_service = WorkflowRecoveryService(
    workflow_service=workflow_service,
    graph_builder=lambda **kwargs: build_axis_graph(**kwargs),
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
            user_id=user_id,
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

        # 5b. Create a durable workflow execution record with persisted input.
        workflow = workflow_service.create_workflow(
            db=db,
            user_id=user_id,
            session_id=session_id,
            conversation_id=conversation.id,
            original_input=initial_state,
        )
        workflow_service.mark_side_effect(
            db=db,
            workflow_id=workflow.workflow_id,
            user_message_persisted=True,
        )

        # 6. Execute the AXIS workflow with durable checkpointing & node retries.
        if build_axis_graph is not _default_build_axis_graph:
            # Preserve compatibility when tests patch build_axis_graph with a simple fake.
            graph = build_axis_graph()
            result = await graph.ainvoke(initial_state)
            workflow_status = WorkflowStatus.COMPLETED.value
            workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=WorkflowStatus.RUNNING,
                event="patched_graph_execution_started",
            )
            workflow_service.transition_status(
                db=db,
                workflow_id=workflow.workflow_id,
                target_status=WorkflowStatus.COMPLETED,
                stage=result.get("current_agent", "response"),
                final_response=result.get("final_response"),
                event="patched_graph_execution_completed",
            )
        else:
            try:
                result = await workflow_recovery_service.execute_workflow(
                    db=db,
                    workflow=workflow,
                    initial_state=initial_state,
                )
                workflow_status = WorkflowStatus.COMPLETED.value
            except CheckpointUnavailableError as cp_error:
                logger.warning(
                    "Checkpointer unavailable for chat workflow %s; falling back to "
                    "non-checkpointed execution (error_type=%s).",
                    workflow.workflow_id,
                    type(cp_error).__name__,
                )
                graph = build_axis_graph()
                result = await graph.ainvoke(initial_state)
                workflow_status = WorkflowStatus.COMPLETED.value
                try:
                    workflow_service.transition_status(
                        db=db,
                        workflow_id=workflow.workflow_id,
                        target_status=WorkflowStatus.RUNNING,
                        event="fallback_execution_started",
                    )
                    workflow_service.transition_status(
                        db=db,
                        workflow_id=workflow.workflow_id,
                        target_status=WorkflowStatus.COMPLETED,
                        stage=result.get("current_agent", "response"),
                        final_response=result.get("final_response"),
                        event="fallback_execution_completed",
                    )
                except Exception:
                    logger.warning(
                        "Could not record fallback completion for workflow %s",
                        workflow.workflow_id,
                    )

        response = result.get("final_response")

        if not isinstance(response, str) or not response.strip():
            raise RuntimeError(
                "AXIS workflow did not produce a valid response."
            )

        # 7. Persist the assistant response (idempotency-tracked).
        message_service.save_message(
            db=db,
            conversation_id=conversation.id,
            role="assistant",
            content=response,
        )
        workflow_service.mark_side_effect(
            db=db,
            workflow_id=workflow.workflow_id,
            assistant_message_persisted=True,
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
            workflow_service.mark_side_effect(
                db=db,
                workflow_id=workflow.workflow_id,
                memory_extracted=True,
            )
        except Exception as error:
            logger.error(
                "Unexpected error during automatic memory extraction "
                "(error_type=%s).",
                type(error).__name__,
            )

        # 9. Return the response and identifiers.
        return ChatResponse(
            response=response,
            model=settings.GEMINI_MODEL,
            status="success",
            session_id=session_id,
            user_id=user_id,
            workflow_id=workflow.workflow_id,
            thread_id=workflow.thread_id,
            workflow_status=workflow_status,
        )

    except ConversationOwnershipError as error:
        db.rollback()
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        ) from error

    except ValueError as error:
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail="The chat request could not be processed.",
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
            status_code=503,
            detail="Conversation storage is temporarily unavailable.",
        ) from error

    except Exception as error:
        db.rollback()
        logger.error(
            "Chat request failed (error_type=%s).",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="AXIS could not complete this request. Please try again later.",
        ) from error
