"""Custom exceptions for AXIS workflow recovery, retries, and lifecycle."""


class WorkflowError(Exception):
    """Base exception for workflow execution and recovery errors."""


class TransientWorkflowError(WorkflowError):
    """Error indicating a temporary failure that is eligible for retry."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status_code = status_code


class PermanentWorkflowError(WorkflowError):
    """Error indicating a non-retryable failure."""


class WorkflowNotFoundError(WorkflowError):
    """Raised when a workflow execution record cannot be found."""


class WorkflowOwnershipError(WorkflowError):
    """Raised when a user attempts to access a workflow they do not own."""


class WorkflowStateTransitionError(WorkflowError):
    """Raised when an invalid or contradictory status transition is attempted."""


class WorkflowNotResumableError(WorkflowError):
    """Raised when attempting to resume a workflow that is not eligible."""


class WorkflowAlreadyRunningError(WorkflowError):
    """Raised when concurrent execution or recovery holds an active lease."""


class CheckpointUnavailableError(WorkflowError):
    """Raised when durable workflow checkpoint storage is unavailable."""
