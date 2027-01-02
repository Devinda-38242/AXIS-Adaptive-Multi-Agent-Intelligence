"""User-scoped workflow listing, details, status, and recovery endpoints."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.models import User
from app.db.session import get_db
from app.schemas.workflow import (
    WorkflowDetailResponse,
    WorkflowListResponse,
    WorkflowResumeResponse,
    WorkflowStatus,
    WorkflowStatusCount,
    WorkflowStatusResponse,
    WorkflowSummary,
)
from app.security.auth import get_current_user, require_csrf
from app.services.datasets import DatasetNotFoundError
from app.services.memory import MemoryExtractionService, MemoryService, MessageService
from app.services.workflow import (
    CheckpointUnavailableError,
    WorkflowAlreadyRunningError,
    WorkflowNotFoundError,
    WorkflowNotResumableError,
    WorkflowOwnershipError,
    WorkflowRecoveryService,
    WorkflowService,
)

router = APIRouter()
logger = get_logger(__name__)

workflow_service = WorkflowService()
workflow_recovery_service = WorkflowRecoveryService(workflow_service=workflow_service)
message_service = MessageService()
memory_service = MemoryService()
memory_extraction_service = MemoryExtractionService(memory_service=memory_service)


def _duration_ms(workflow) -> int | None:
    if workflow.started_at is None:
        return None
    ended_at = workflow.completed_at
    if ended_at is None and workflow.status in {
        WorkflowStatus.FAILED.value,
        WorkflowStatus.INTERRUPTED.value,
    }:
        ended_at = workflow.updated_at
    if ended_at is None:
        ended_at = datetime.now(UTC)
    started_at = workflow.started_at
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=UTC)
    if ended_at.tzinfo is None:
        ended_at = ended_at.replace(tzinfo=UTC)
    return max(0, int((ended_at - started_at).total_seconds() * 1000))


def _execution_type(workflow) -> str:
    original_input = workflow.original_input
    if isinstance(original_input, dict):
        if original_input.get("analysis_run_id"):
            return "Dataset Intelligence"
        if original_input.get("dataset_id"):
            return "Dataset-assisted AI Workspace"
        if original_input.get("conversation_id") or original_input.get("session_id"):
            return "AI Workspace"
    if workflow.conversation_id or workflow.session_id:
        return "AI Workspace"
    return "AXIS Workflow"


@router.get("/workflows", response_model=WorkflowListResponse)
def list_workflows(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    status: WorkflowStatus | None = Query(default=None),  # noqa: B008
    search: str | None = Query(default=None, max_length=120),
    db: Session = Depends(get_db),  # noqa: B008
    current_user: User = Depends(get_current_user),  # noqa: B008
) -> WorkflowListResponse:
    """Return the authenticated user's workflow catalogue and real status counts."""
    try:
        items, total, counts = workflow_service.list_workflows(
            db,
            user_id=current_user.id,
            offset=offset,
            limit=limit,
            status=status,
            search=search,
        )
        summaries = []
        for workflow in items:
            resumable = workflow_recovery_service.can_resume(
                db=db,
                workflow_id=workflow.workflow_id,
                user_id=current_user.id,
            )
            summaries.append(
                WorkflowSummary(
                    workflow_id=workflow.workflow_id,
                    thread_id=workflow.thread_id,
                    status=WorkflowStatus(workflow.status),
                    execution_type=_execution_type(workflow),
                    current_stage=workflow.current_stage,
                    failed_node=workflow.failed_node,
                    retry_count=workflow.retry_count,
                    max_retries=workflow.max_retries,
                    recovery_attempts=workflow.recovery_attempts,
                    resumable=resumable,
                    last_error_type=workflow.last_error_type,
                    created_at=workflow.created_at,
                    updated_at=workflow.updated_at,
                    started_at=workflow.started_at,
                    completed_at=workflow.completed_at,
                    duration_ms=_duration_ms(workflow),
                )
            )
        return WorkflowListResponse(
            items=summaries,
            total=total,
            offset=offset,
            limit=limit,
            status_counts=[
                WorkflowStatusCount(status=key, count=count)
                for key, count in counts.items()
            ],
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error listing workflows (error_type=%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Workflow metadata storage is temporarily unavailable.",
        ) from exc


@router.get("/workflows/{workflow_id}", response_model=WorkflowDetailResponse)
async def get_workflow_details(
    workflow_id: str,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    current_user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
):
    """Retrieve workflow execution metadata for the owning user."""

    try:
        wf = workflow_recovery_service.get_workflow(
            db=db,
            workflow_id=workflow_id,
            user_id=current_user.id,
        )
        resumable = workflow_recovery_service.can_resume(
            db=db,
            workflow_id=workflow_id,
            user_id=current_user.id,
        )
        return WorkflowDetailResponse(
            workflow_id=wf.workflow_id,
            thread_id=wf.thread_id,
            user_id=wf.user_id,
            session_id=wf.session_id,
            conversation_id=wf.conversation_id,
            status=WorkflowStatus(wf.status),
            current_stage=wf.current_stage,
            failed_node=wf.failed_node,
            retry_count=wf.retry_count,
            max_retries=wf.max_retries,
            recovery_attempts=wf.recovery_attempts,
            resumable=resumable,
            last_error=(
                "Workflow execution failed; see last_error_type for diagnostics."
                if wf.last_error
                else None
            ),
            last_error_type=wf.last_error_type,
            execution_history=[
                {
                    key: entry[key]
                    for key in ("timestamp", "event", "status", "stage", "retry_attempt")
                    if key in entry
                }
                for entry in (wf.execution_history or [])
                if isinstance(entry, dict)
            ],
            user_message_persisted=wf.user_message_persisted,
            assistant_message_persisted=wf.assistant_message_persisted,
            memory_extracted=wf.memory_extracted,
            created_at=wf.created_at,
            updated_at=wf.updated_at,
            started_at=wf.started_at,
            completed_at=wf.completed_at,
            duration_ms=_duration_ms(wf),
        )

    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Database error fetching workflow %s (error_type=%s).",
            workflow_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Workflow metadata storage is temporarily unavailable.",
        ) from exc
    except Exception as exc:
        logger.error(
            "Workflow details request failed (error_type=%s).",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Workflow details are temporarily unavailable.",
        ) from exc


@router.get("/workflows/{workflow_id}/status", response_model=WorkflowStatusResponse)
async def get_workflow_status(
    workflow_id: str,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    current_user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
):
    """Retrieve lightweight execution status for the owning user."""

    try:
        wf = workflow_recovery_service.get_workflow(
            db=db,
            workflow_id=workflow_id,
            user_id=current_user.id,
        )
        resumable = workflow_recovery_service.can_resume(
            db=db,
            workflow_id=workflow_id,
            user_id=current_user.id,
        )
        return WorkflowStatusResponse(
            workflow_id=wf.workflow_id,
            thread_id=wf.thread_id,
            user_id=wf.user_id,
            status=WorkflowStatus(wf.status),
            current_stage=wf.current_stage,
            failed_node=wf.failed_node,
            retry_count=wf.retry_count,
            max_retries=wf.max_retries,
            recovery_attempts=wf.recovery_attempts,
            resumable=resumable,
            last_error_type=wf.last_error_type,
            updated_at=wf.updated_at,
            completed_at=wf.completed_at,
        )

    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Database error fetching workflow status %s (error_type=%s).",
            workflow_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Workflow metadata storage is temporarily unavailable.",
        ) from exc
    except Exception as exc:
        logger.error(
            "Workflow status request failed (error_type=%s).",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Workflow status is temporarily unavailable.",
        ) from exc


@router.post(
    "/workflows/{workflow_id}/resume",
    response_model=WorkflowResumeResponse,
    dependencies=[Depends(require_csrf)],
)
async def resume_workflow_endpoint(
    workflow_id: str,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
    current_user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
):
    """Resume an eligible INTERRUPTED or PENDING workflow from its checkpoint."""

    try:
        updated, result = await workflow_recovery_service.resume_workflow(
            db=db,
            workflow_id=workflow_id,
            user_id=current_user.id,
        )

        final_response = updated.final_response or result.get("final_response")

        # Idempotent post-workflow side effects: only run if not already completed.
        if (
            updated.conversation_id
            and final_response
            and not updated.assistant_message_persisted
        ):
            try:
                message_service.save_message(
                    db=db,
                    conversation_id=updated.conversation_id,
                    role="assistant",
                    content=final_response,
                )
                workflow_service.mark_side_effect(
                    db=db,
                    workflow_id=updated.workflow_id,
                    assistant_message_persisted=True,
                )
            except SQLAlchemyError as exc:
                db.rollback()
                logger.error(
                    "Failed to persist recovered assistant message for workflow %s "
                    "(error_type=%s).",
                    updated.workflow_id,
                    type(exc).__name__,
                )

        if (
            final_response
            and updated.original_input
            and not updated.memory_extracted
        ):
            user_message = str(updated.original_input.get("user_request", "")).strip()
            if user_message:
                try:
                    await memory_extraction_service.extract_and_store(
                        db=db,
                        user_id=updated.user_id,
                        user_message=user_message,
                        assistant_response=final_response,
                        conversation_history=updated.original_input.get("conversation_history"),
                        session_id=updated.session_id,
                        conversation_id=updated.conversation_id,
                    )
                    workflow_service.mark_side_effect(
                        db=db,
                        workflow_id=updated.workflow_id,
                        memory_extracted=True,
                    )
                except Exception as exc:  # noqa: BLE001 - recovery memory extraction is best-effort.
                    logger.error(
                        "Unexpected error extracting memories after workflow recovery %s",
                        updated.workflow_id,
                        extra={"error_type": type(exc).__name__},
                    )

        return WorkflowResumeResponse(
            workflow_id=updated.workflow_id,
            thread_id=updated.thread_id,
            user_id=updated.user_id,
            status=WorkflowStatus(updated.status),
            current_stage=updated.current_stage,
            recovery_attempts=updated.recovery_attempts,
            response=final_response,
            message="Workflow resumed and completed successfully.",
        )

    except WorkflowNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowOwnershipError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except WorkflowAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WorkflowNotResumableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Workflow dataset not found.",
        ) from exc
    except CheckpointUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="Workflow recovery is temporarily unavailable.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Database error resuming workflow %s (error_type=%s).",
            workflow_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Workflow storage is temporarily unavailable.",
        ) from exc
    except Exception as exc:
        logger.error(
            "Failed to resume workflow %s (error_type=%s).",
            workflow_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Workflow recovery failed. Please try again later.",
        ) from exc
