from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class WorkflowStatus(str, Enum):
    """Structured workflow execution lifecycle statuses."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    INTERRUPTED = "INTERRUPTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class WorkflowHistoryEntry(BaseModel):
    """Structured event recorded in workflow execution history."""

    timestamp: str
    event: str
    status: str
    stage: str | None = None
    retry_attempt: int | None = None
    detail: str | None = None


class WorkflowStatusResponse(BaseModel):
    """Lightweight status view for GET /api/v1/workflows/{workflow_id}/status."""

    workflow_id: str
    thread_id: str
    user_id: str
    status: WorkflowStatus
    current_stage: str | None = None
    failed_node: str | None = None
    retry_count: int
    max_retries: int
    recovery_attempts: int
    resumable: bool
    last_error_type: str | None = None
    updated_at: datetime
    completed_at: datetime | None = None


class WorkflowDetailResponse(BaseModel):
    """Detailed workflow metadata view (excludes raw internal checkpoint state)."""

    workflow_id: str
    thread_id: str
    user_id: str
    session_id: str | None = None
    conversation_id: str | None = None
    status: WorkflowStatus
    current_stage: str | None = None
    failed_node: str | None = None
    retry_count: int
    max_retries: int
    recovery_attempts: int
    resumable: bool
    last_error: str | None = None
    last_error_type: str | None = None
    execution_history: list[dict[str, Any]] = Field(default_factory=list)
    user_message_persisted: bool = False
    assistant_message_persisted: bool = False
    memory_extracted: bool = False
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class WorkflowResumeRequest(BaseModel):
    """Request body for POST /api/v1/workflows/{workflow_id}/resume."""

    user_id: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Owner identifier matching the workflow's user_id.",
    )

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("user_id cannot be empty.")
        return value


class WorkflowResumeResponse(BaseModel):
    """Response returned after resuming an eligible workflow."""

    workflow_id: str
    thread_id: str
    user_id: str
    status: WorkflowStatus
    current_stage: str | None = None
    recovery_attempts: int
    response: str | None = None
    message: str
