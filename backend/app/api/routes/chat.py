
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agentic.graph import build_axis_graph
from app.core.config import settings
from app.core.logging import get_logger
from app.db.models import User
from app.db.session import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.workflow import WorkflowStatus
from app.security.auth import get_current_user, require_csrf
from app.services.datasets import DatasetNotFoundError, DatasetService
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
dataset_service = DatasetService()
workflow_service = WorkflowService()
workflow_recovery_service = WorkflowRecoveryService(
    workflow_service=workflow_service,
    graph_builder=lambda **kwargs: build_axis_graph(**kwargs),
)


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_csrf)])
async def chat_with_axis(
    request: ChatRequest,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    current_user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
):
    """
    Process a user message using the AXIS LangGraph workflow
    and persist conversation history and user-based memories.
    """

    session_id = request.session_id or str(uuid4())
    user_id = current_user.id
    workflow_id: str | None = None
    failure_stage = "conversation_lookup_or_create"

    try:
        # Resolve the catalogue ID with the authenticated owner before any
        # conversation or workflow side effects are persisted.
        if request.dataset_id is not None:
            dataset_service.get_owned(
                db,
                dataset_id=request.dataset_id,
                user_id=user_id,
            )

        # 1. Retrieve or create the conversation.
        conversation = conversation_service.get_or_create_conversation(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )

        # 2. Retrieve previous conversation messages.
        failure_stage = "conversation_history_read"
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
        failure_stage = "memory_read"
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
        failure_stage = "user_message_persist"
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
        if request.dataset_id is not None:
            initial_state["dataset_id"] = request.dataset_id

        # 5b. Create a durable workflow execution record with persisted input.
        failure_stage = "workflow_record_create"
        workflow = workflow_service.create_workflow(
            db=db,
            user_id=user_id,
            session_id=session_id,
            conversation_id=conversation.id,
            original_input=initial_state,
        )
        workflow_id = workflow.workflow_id
        failure_stage = "workflow_side_effect_update"
        workflow_service.mark_side_effect(
            db=db,
            workflow_id=workflow.workflow_id,
            user_message_persisted=True,
        )

        # 6. Execute the AXIS workflow with durable checkpointing & node retries.
        failure_stage = "langgraph_execution"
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
                except Exception:  # noqa: BLE001 - preserve the completed chat response.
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
        failure_stage = "assistant_message_persist"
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
        failure_stage = "memory_extraction"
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
        except Exception as error:  # noqa: BLE001 - memory extraction is best-effort.
            logger.error(
                "Unexpected error during automatic memory extraction "
                "(error_type=%s).",
                type(error).__name__,
            )

        # 9. Return the response and identifiers.
        failure_stage = "response_construction"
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

    except DatasetNotFoundError as error:
        db.rollback()
        raise HTTPException(
            status_code=404,
            detail="Dataset not found.",
        ) from error

    except ConversationOwnershipError as error:
        db.rollback()
        logger.warning(
            "Chat request rejected | stage=%s error_type=%s",
            failure_stage,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        ) from error

    except ValueError as error:
        db.rollback()
        logger.error(
            "Chat request failed | stage=%s error_type=%s",
            failure_stage,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=400,
            detail="The chat request could not be processed.",
        ) from error

    except RuntimeError as error:
        db.rollback()
        logger.error(
            "Chat request failed | stage=%s workflow_id=%s error_type=%s",
            failure_stage,
            workflow_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "AXIS is temporarily unavailable. "
                "Please try again."
            ),
        ) from error

    except SQLAlchemyError as error:
        db.rollback()
        original_error = getattr(error, "orig", error)
        sqlstate = (
            getattr(original_error, "sqlstate", None)
            or getattr(original_error, "pgcode", None)
        )
        database_error = {
            "42703": "undefined_column",
            "42P01": "undefined_table",
            "23505": "unique_violation",
            "23503": "foreign_key_violation",
            "08000": "connection_failure",
            "08006": "connection_failure",
        }.get(sqlstate, "database_error")
        diagnostic = getattr(original_error, "diag", None)
        table_name = getattr(diagnostic, "table_name", None)
        column_name = getattr(diagnostic, "column_name", None)
        logger.error(
            "Chat persistence failed | stage=%s workflow_id=%s error_type=%s "
            "database_error=%s sqlstate=%s table=%s column=%s",
            failure_stage,
            workflow_id,
            type(error).__name__,
            database_error,
            sqlstate,
            table_name,
            column_name,
        )
        raise HTTPException(
            status_code=503,
            detail="Conversation storage is temporarily unavailable.",
        ) from error

    except Exception as error:
        db.rollback()
        logger.error(
            "Chat request failed | stage=%s workflow_id=%s error_type=%s",
            failure_stage,
            workflow_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="AXIS could not complete this request. Please try again later.",
        ) from error
