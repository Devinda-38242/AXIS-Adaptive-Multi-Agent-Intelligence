"""Workflow execution metadata service with atomic locking and stale lease detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import get_logger
from app.db.models.workflow_execution import WorkflowExecution
from app.schemas.workflow import WorkflowStatus
from app.services.workflow.exceptions import (
    WorkflowAlreadyRunningError,
    WorkflowNotFoundError,
    WorkflowNotResumableError,
    WorkflowOwnershipError,
    WorkflowStateTransitionError,
)

logger = get_logger(__name__)

# Valid forward state transitions (prevents contradictory lifecycle updates).
ALLOWED_TRANSITIONS: dict[WorkflowStatus, frozenset[WorkflowStatus]] = {
    WorkflowStatus.PENDING: frozenset(
        {
            WorkflowStatus.RUNNING,
            WorkflowStatus.INTERRUPTED,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.RUNNING: frozenset(
        {
            WorkflowStatus.RETRYING,
            WorkflowStatus.INTERRUPTED,
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.RETRYING: frozenset(
        {
            WorkflowStatus.RUNNING,
            WorkflowStatus.INTERRUPTED,
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.INTERRUPTED: frozenset(
        {
            WorkflowStatus.RUNNING,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.FAILED: frozenset(),
    WorkflowStatus.COMPLETED: frozenset(),
}

RESUMABLE_STATUSES = frozenset({WorkflowStatus.INTERRUPTED, WorkflowStatus.PENDING})

_SENSITIVE_INPUT_KEYS = frozenset(
    {
        "apikey",
        "clientsecret",
        "password",
        "secret",
        "token",
        "accesstoken",
        "authorization",
        "credential",
        "credentials",
        "privatekey",
        "geminiapikey",
    }
)
_SENSITIVE_INPUT_KEY_FRAGMENTS = frozenset(
    {"apikey", "password", "secret", "token", "authorization", "credential", "privatekey"}
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def sanitize_workflow_input(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Persist only JSON-serializable, non-sensitive workflow inputs."""

    if payload is None:
        return None

    def sanitize_value(value: Any) -> Any:
        if isinstance(value, dict):
            return sanitize_workflow_input(value) or {}
        if isinstance(value, list):
            return [
                safe_item
                for item in value
                if (safe_item := sanitize_value(item)) is not _OMIT
            ]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return _OMIT

    sanitized: dict[str, Any] = {}
    for key, value in payload.items():
        normalized_key = "".join(
            character
            for character in str(key).casefold()
            if character.isalnum()
        )
        if normalized_key in _SENSITIVE_INPUT_KEYS or any(
            fragment in normalized_key
            for fragment in _SENSITIVE_INPUT_KEY_FRAGMENTS
        ):
            continue
        safe_value = sanitize_value(value)
        if safe_value is not _OMIT:
            sanitized[str(key)] = safe_value
    return sanitized


_OMIT = object()


def _append_history(
    workflow: WorkflowExecution,
    *,
    event: str,
    status: str,
    stage: str | None = None,
    retry_attempt: int | None = None,
    detail: str | None = None,
) -> None:
    history = list(workflow.execution_history or [])
    history.append(
        {
            "timestamp": _utcnow().isoformat(),
            "event": event,
            "status": status,
            "stage": stage,
            "retry_attempt": retry_attempt,
            "detail": detail,
        }
    )
    workflow.execution_history = history


class WorkflowService:
    """Manage durable workflow execution metadata, leases, and state transitions."""

    def create_workflow(
        self,
        db: Session,
        *,
        user_id: str,
        session_id: str | None = None,
        conversation_id: str | None = None,
        original_input: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        max_retries: int | None = None,
        workflow_id: str | None = None,
        thread_id: str | None = None,
    ) -> WorkflowExecution:
        """Create a new PENDING workflow execution with unique IDs."""

        clean_user_id = user_id.strip()
        if not clean_user_id:
            raise ValueError("user_id cannot be empty.")

        # Idempotency reuse if a matching workflow already exists for this user.
        if idempotency_key:
            existing = db.scalar(
                select(WorkflowExecution).where(
                    WorkflowExecution.user_id == clean_user_id,
                    WorkflowExecution.idempotency_key == idempotency_key,
                )
            )
            if existing is not None:
                return existing

        wid = workflow_id or str(uuid4())
        tid = thread_id or f"wf-{wid}"
        now = _utcnow()
        workflow = WorkflowExecution(
            workflow_id=wid,
            thread_id=tid,
            user_id=clean_user_id,
            session_id=session_id,
            conversation_id=conversation_id,
            status=WorkflowStatus.PENDING.value,
            current_stage="created",
            retry_count=0,
            max_retries=(
                settings.WORKFLOW_MAX_RETRIES if max_retries is None else max_retries
            ),
            recovery_attempts=0,
            idempotency_key=idempotency_key,
            original_input=sanitize_workflow_input(original_input),
            execution_history=[],
            created_at=now,
            updated_at=now,
        )
        _append_history(
            workflow,
            event="workflow_created",
            status=WorkflowStatus.PENDING.value,
            stage="created",
        )
        db.add(workflow)
        db.commit()
        db.refresh(workflow)

        logger.info(
            "Workflow created | workflow_id=%s thread_id=%s",
            workflow.workflow_id,
            workflow.thread_id,
        )
        return workflow

    def get_workflow(
        self,
        db: Session,
        workflow_id: str,
        user_id: str,
    ) -> WorkflowExecution:
        """Fetch a workflow enforcing user ownership."""

        workflow = db.scalar(
            select(WorkflowExecution).where(
                WorkflowExecution.workflow_id == workflow_id
            )
        )
        if workflow is None:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' was not found.")

        if workflow.user_id != user_id.strip():
            raise WorkflowOwnershipError(
                "You do not have permission to access this workflow."
            )

        return workflow

    def list_workflows(
        self,
        db: Session,
        *,
        user_id: str,
        offset: int = 0,
        limit: int = 20,
        status: WorkflowStatus | None = None,
        search: str | None = None,
    ) -> tuple[list[WorkflowExecution], int, dict[WorkflowStatus, int]]:
        """List and count only workflows owned by the authenticated user."""
        owner_id = user_id.strip()
        if not owner_id:
            raise ValueError("user_id cannot be empty.")

        owned = select(WorkflowExecution).where(WorkflowExecution.user_id == owner_id)
        if status is not None:
            owned = owned.where(WorkflowExecution.status == status.value)
        if search:
            term = f"%{search.strip()}%"
            owned = owned.where(
                or_(
                    WorkflowExecution.workflow_id.ilike(term),
                    WorkflowExecution.thread_id.ilike(term),
                    WorkflowExecution.current_stage.ilike(term),
                )
            )

        total = db.scalar(select(func.count()).select_from(owned.subquery())) or 0
        items = list(
            db.scalars(
                owned.order_by(WorkflowExecution.created_at.desc(), WorkflowExecution.workflow_id.desc())
                .offset(offset)
                .limit(limit)
            ).all()
        )

        count_rows = db.execute(
            select(WorkflowExecution.status, func.count())
            .where(WorkflowExecution.user_id == owner_id)
            .group_by(WorkflowExecution.status)
        ).all()
        status_counts = {item: 0 for item in WorkflowStatus}
        for workflow_status, count in count_rows:
            try:
                status_counts[WorkflowStatus(workflow_status)] = int(count)
            except ValueError:
                continue
        return items, int(total), status_counts

    def is_lease_expired(
        self,
        workflow: WorkflowExecution,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Return True if a RUNNING/RETRYING workflow's lease has expired."""

        if workflow.status not in {
            WorkflowStatus.RUNNING.value,
            WorkflowStatus.RETRYING.value,
        }:
            return False

        current_time = _ensure_utc(now or _utcnow())
        lease_expiry = _ensure_utc(workflow.lease_expires_at)
        if lease_expiry is None:
            return False
        return current_time >= lease_expiry

    def mark_stale_workflows_interrupted(
        self,
        db: Session,
        *,
        now: datetime | None = None,
    ) -> int:
        """
        Detect RUNNING/RETRYING workflows whose lease has expired (e.g., due to
        process crash or backend restart) and transition them to INTERRUPTED.
        """

        current_time = _ensure_utc(now or _utcnow())
        stmt = select(WorkflowExecution).where(
            WorkflowExecution.status.in_(
                [WorkflowStatus.RUNNING.value, WorkflowStatus.RETRYING.value]
            ),
            WorkflowExecution.lease_expires_at.is_not(None),
            WorkflowExecution.lease_expires_at <= current_time,
        )
        stale_workflows = list(db.scalars(stmt).all())
        if not stale_workflows:
            return 0

        count = 0
        for workflow in stale_workflows:
            result = db.execute(
                update(WorkflowExecution)
                .where(
                    WorkflowExecution.workflow_id == workflow.workflow_id,
                    WorkflowExecution.status.in_(
                        [WorkflowStatus.RUNNING.value, WorkflowStatus.RETRYING.value]
                    ),
                    WorkflowExecution.lease_expires_at <= current_time,
                )
                .values(
                    status=WorkflowStatus.INTERRUPTED.value,
                    lease_expires_at=None,
                    last_error="Execution lease expired (likely unexpected process termination).",
                    last_error_type="LeaseExpired",
                    updated_at=current_time,
                )
                .execution_options(synchronize_session=False)
            )
            if result.rowcount == 1:
                count += 1
                db.refresh(workflow)
                _append_history(
                    workflow,
                    event="workflow_interrupted_stale_lease",
                    status=WorkflowStatus.INTERRUPTED.value,
                    stage=workflow.current_stage,
                    detail="Transitioned from stale RUNNING/RETRYING state to INTERRUPTED.",
                )
                logger.warning(
                    "Stale workflow marked INTERRUPTED | workflow_id=%s thread_id=%s stage=%s",
                    workflow.workflow_id,
                    workflow.thread_id,
                    workflow.current_stage,
                )

        db.commit()
        return count

    def claim_for_execution(
        self,
        db: Session,
        *,
        workflow_id: str,
        user_id: str,
        is_recovery: bool = False,
        lease_seconds: int | None = None,
    ) -> WorkflowExecution:
        """
        Atomically transition an eligible workflow to RUNNING and acquire a lease.

        Uses a conditional database UPDATE so concurrent callers cannot execute
        or recover the same workflow simultaneously.
        """

        workflow = self.get_workflow(db, workflow_id=workflow_id, user_id=user_id)
        now = _utcnow()
        lease_ttl = (
            settings.WORKFLOW_LEASE_TIMEOUT_SECONDS
            if lease_seconds is None
            else lease_seconds
        )
        lease_until = now + timedelta(seconds=max(1, lease_ttl))

        # Auto-release stale leases if expired.
        if self.is_lease_expired(workflow, now=now):
            self.mark_stale_workflows_interrupted(db, now=now)
            db.refresh(workflow)

        current_status = WorkflowStatus(workflow.status)
        if current_status == WorkflowStatus.COMPLETED:
            raise WorkflowNotResumableError("Workflow has already completed.")
        if current_status == WorkflowStatus.FAILED:
            raise WorkflowNotResumableError(
                "Workflow has permanently failed and cannot be resumed automatically."
            )
        if current_status in {WorkflowStatus.RUNNING, WorkflowStatus.RETRYING}:
            raise WorkflowAlreadyRunningError(
                "Workflow is currently running or retrying."
            )
        if current_status not in RESUMABLE_STATUSES:
            raise WorkflowNotResumableError(
                f"Workflow in status '{current_status.value}' cannot be resumed."
            )

        values: dict[str, Any] = {
            "status": WorkflowStatus.RUNNING.value,
            "failed_node": None,
            "heartbeat_at": now,
            "lease_expires_at": lease_until,
            "updated_at": now,
        }
        if workflow.started_at is None:
            values["started_at"] = now
        if is_recovery:
            values["recovery_attempts"] = WorkflowExecution.recovery_attempts + 1

        # Atomic compare-and-swap at the database level.
        allowed_from = [s.value for s in RESUMABLE_STATUSES]
        result = db.execute(
            update(WorkflowExecution)
            .where(
                WorkflowExecution.workflow_id == workflow_id,
                WorkflowExecution.user_id == user_id.strip(),
                WorkflowExecution.status.in_(allowed_from),
            )
            .values(**values)
        )
        if result.rowcount != 1:
            db.rollback()
            raise WorkflowAlreadyRunningError(
                "Concurrent execution or recovery claimed this workflow."
            )

        db.commit()
        db.refresh(workflow)
        _append_history(
            workflow,
            event="recovery_started" if is_recovery else "workflow_started",
            status=WorkflowStatus.RUNNING.value,
            stage=workflow.current_stage,
            retry_attempt=workflow.retry_count,
        )
        db.commit()
        db.refresh(workflow)

        logger.info(
            "Workflow claimed | workflow_id=%s thread_id=%s is_recovery=%s recovery_attempts=%d",
            workflow.workflow_id,
            workflow.thread_id,
            is_recovery,
            workflow.recovery_attempts,
        )
        return workflow

    def can_resume(self, db: Session, workflow_id: str, user_id: str) -> bool:
        """Return True if the workflow belongs to user_id and is eligible for resume."""

        workflow = self.get_workflow(db, workflow_id=workflow_id, user_id=user_id)
        if self.is_lease_expired(workflow):
            return True
        return WorkflowStatus(workflow.status) in RESUMABLE_STATUSES

    def refresh_lease(
        self,
        db: Session,
        workflow_id: str,
        *,
        stage: str | None = None,
        lease_seconds: int | None = None,
    ) -> None:
        """Refresh heartbeat and lease expiry while a workflow is actively running."""

        now = _utcnow()
        lease_ttl = (
            settings.WORKFLOW_LEASE_TIMEOUT_SECONDS
            if lease_seconds is None
            else lease_seconds
        )
        values: dict[str, Any] = {
            "heartbeat_at": now,
            "lease_expires_at": now + timedelta(seconds=max(1, lease_ttl)),
            "updated_at": now,
        }
        if stage is not None:
            values["current_stage"] = stage

        db.execute(
            update(WorkflowExecution)
            .where(
                WorkflowExecution.workflow_id == workflow_id,
                WorkflowExecution.status.in_(
                    [WorkflowStatus.RUNNING.value, WorkflowStatus.RETRYING.value]
                ),
            )
            .values(**values)
        )
        db.commit()

    def transition_status(
        self,
        db: Session,
        workflow_id: str,
        target_status: WorkflowStatus,
        *,
        stage: str | None = None,
        failed_node: str | None = None,
        retry_count: int | None = None,
        error: str | None = None,
        error_type: str | None = None,
        final_response: str | None = None,
        event: str | None = None,
    ) -> WorkflowExecution:
        """Apply a validated status transition and append a structured history entry."""

        workflow = db.scalar(
            select(WorkflowExecution).where(
                WorkflowExecution.workflow_id == workflow_id
            )
        )
        if workflow is None:
            raise WorkflowNotFoundError(f"Workflow '{workflow_id}' was not found.")

        current = WorkflowStatus(workflow.status)
        if target_status != current and target_status not in ALLOWED_TRANSITIONS[current]:
            raise WorkflowStateTransitionError(
                f"Invalid workflow status transition: {current.value} -> {target_status.value}"
            )

        now = _utcnow()
        workflow.status = target_status.value
        workflow.updated_at = now

        if stage is not None:
            workflow.current_stage = stage
        if failed_node is not None:
            workflow.failed_node = failed_node
        if retry_count is not None:
            workflow.retry_count = retry_count
        if error is not None:
            safe_error_type = (error_type or "WorkflowError")[:120]
            workflow.last_error = (
                f"{safe_error_type} occurred during workflow execution."
            )
        if error_type is not None:
            workflow.last_error_type = error_type[:120]
        if final_response is not None:
            workflow.final_response = final_response

        if target_status in {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
            WorkflowStatus.INTERRUPTED,
        }:
            workflow.lease_expires_at = None

        if target_status == WorkflowStatus.COMPLETED:
            workflow.completed_at = now
            workflow.failed_node = None
            workflow.last_error = None
            workflow.last_error_type = None

        _append_history(
            workflow,
            event=event or f"status_{target_status.value.lower()}",
            status=target_status.value,
            stage=workflow.current_stage,
            retry_attempt=workflow.retry_count,
        )

        db.commit()
        db.refresh(workflow)
        return workflow

    def mark_side_effect(
        self,
        db: Session,
        workflow_id: str,
        *,
        user_message_persisted: bool | None = None,
        assistant_message_persisted: bool | None = None,
        memory_extracted: bool | None = None,
    ) -> None:
        """Persist idempotency flags for conversation/memory side effects."""

        values: dict[str, Any] = {"updated_at": _utcnow()}
        if user_message_persisted is not None:
            values["user_message_persisted"] = user_message_persisted
        if assistant_message_persisted is not None:
            values["assistant_message_persisted"] = assistant_message_persisted
        if memory_extracted is not None:
            values["memory_extracted"] = memory_extracted

        db.execute(
            update(WorkflowExecution)
            .where(WorkflowExecution.workflow_id == workflow_id)
            .values(**values)
        )
        db.commit()
