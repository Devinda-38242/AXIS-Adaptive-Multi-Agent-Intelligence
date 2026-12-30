"""Deterministic aggregate success metrics for AXIS workflow executions."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from statistics import fmean, median
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.db.models.workflow_execution import WorkflowExecution
from app.schemas.workflow import WorkflowStatus


class WorkflowMetricsRecord(BaseModel):
    """Privacy-minimal projection of workflow fields needed for evaluation."""

    model_config = ConfigDict(from_attributes=True, extra="ignore")

    status: WorkflowStatus
    retry_count: int = Field(ge=0, strict=True)
    recovery_attempts: int = Field(ge=0, strict=True)
    failed_node: str | None = Field(default=None, max_length=64, strict=True)
    started_at: datetime | None = Field(default=None, strict=True)
    completed_at: datetime | None = Field(default=None, strict=True)

    @field_validator("failed_node")
    @classmethod
    def normalize_failed_node(cls, failed_node: str | None) -> str | None:
        if failed_node is None:
            return None
        normalized = failed_node.strip()
        return normalized or None

    @model_validator(mode="after")
    def validate_timestamps(self) -> WorkflowMetricsRecord:
        if (
            self.status == WorkflowStatus.COMPLETED
            and (self.started_at is None or self.completed_at is None)
        ):
            raise ValueError(
                "Completed workflows require both started_at and completed_at."
            )

        if self.started_at is not None and self.completed_at is not None:
            started_at = _as_utc(self.started_at)
            completed_at = _as_utc(self.completed_at)
            if completed_at < started_at:
                raise ValueError("completed_at cannot be earlier than started_at.")
        return self


class WorkflowFailureStageMetric(BaseModel):
    """Count and share of FAILED workflows attributed to a failure stage."""

    model_config = ConfigDict(extra="forbid")

    failed_node: str | None
    workflow_count: int = Field(ge=1)
    share: float = Field(ge=0.0, le=1.0)


class WorkflowMetricsResult(BaseModel):
    """Aggregate workflow rates, durations, recovery, and failure-stage counts."""

    model_config = ConfigDict(extra="forbid")

    workflow_count: int = Field(ge=0)
    completed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    unresolved_count: int = Field(ge=0)
    resolved_count: int = Field(ge=0)
    workflow_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    workflow_failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    completion_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    completed_duration_count: int = Field(ge=0)
    average_completed_duration_seconds: float | None = Field(default=None, ge=0.0)
    median_completed_duration_seconds: float | None = Field(default=None, ge=0.0)
    workflows_with_retries: int = Field(ge=0)
    total_retry_attempts: int = Field(ge=0)
    retry_frequency: float | None = Field(default=None, ge=0.0, le=1.0)
    workflows_with_recovery_attempts: int = Field(ge=0)
    total_recovery_attempts: int = Field(ge=0)
    recovery_frequency: float | None = Field(default=None, ge=0.0, le=1.0)
    completed_recovery_workflows: int = Field(ge=0)
    failed_recovery_workflows: int = Field(ge=0)
    unresolved_recovery_workflows: int = Field(ge=0)
    resolved_recovery_workflows: int = Field(ge=0)
    recovery_success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_stage_distribution: list[WorkflowFailureStageMetric]

    @model_validator(mode="after")
    def validate_aggregate_counts(self) -> WorkflowMetricsResult:
        if (
            self.completed_count + self.failed_count + self.unresolved_count
            != self.workflow_count
        ):
            raise ValueError("Workflow outcome counts must sum to workflow_count.")
        if self.completed_count + self.failed_count != self.resolved_count:
            raise ValueError("resolved_count must equal completed_count + failed_count.")
        if self.completed_duration_count != self.completed_count:
            raise ValueError(
                "Every completed workflow must contribute a validated duration."
            )
        if self.workflows_with_retries > self.workflow_count:
            raise ValueError("Retry workflow count cannot exceed workflow_count.")
        if self.workflows_with_recovery_attempts > self.workflow_count:
            raise ValueError(
                "Recovery workflow count cannot exceed workflow_count."
            )
        if (
            self.completed_recovery_workflows
            + self.failed_recovery_workflows
            != self.resolved_recovery_workflows
        ):
            raise ValueError(
                "Resolved recovery count must equal completed and failed recovery counts."
            )
        if (
            self.resolved_recovery_workflows
            + self.unresolved_recovery_workflows
            != self.workflows_with_recovery_attempts
        ):
            raise ValueError(
                "Recovery outcome counts must sum to workflows with recovery attempts."
            )

        distribution_count = sum(
            item.workflow_count for item in self.failure_stage_distribution
        )
        if distribution_count != self.failed_count:
            raise ValueError(
                "Failure-stage counts must account for every failed workflow."
            )
        if self.failed_count == 0 and self.failure_stage_distribution:
            raise ValueError(
                "Failure-stage distribution must be empty when no workflows failed."
            )
        if self.failed_count > 0 and not self.failure_stage_distribution:
            raise ValueError(
                "Failure-stage distribution must include failed workflows."
            )
        return self


def _as_utc(value: datetime) -> datetime:
    """Normalize timestamps consistently with workflow_service._ensure_utc."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate_workflow_metrics(
    workflows: list[WorkflowExecution | WorkflowMetricsRecord | dict[str, Any]],
) -> WorkflowMetricsResult:
    """Calculate privacy-safe workflow metrics from records or field mappings."""

    if not isinstance(workflows, list):
        raise TypeError("Workflows must be provided as a list.")

    records = [
        WorkflowMetricsRecord.model_validate(workflow, from_attributes=True)
        for workflow in workflows
    ]
    completed = [
        record
        for record in records
        if record.status == WorkflowStatus.COMPLETED
    ]
    failed = [
        record for record in records if record.status == WorkflowStatus.FAILED
    ]
    unresolved = [
        record
        for record in records
        if record.status
        not in {WorkflowStatus.COMPLETED, WorkflowStatus.FAILED}
    ]
    resolved_count = len(completed) + len(failed)

    durations = [
        (
            _as_utc(record.completed_at) - _as_utc(record.started_at)
        ).total_seconds()
        for record in completed
        if record.started_at is not None and record.completed_at is not None
    ]

    retrying_workflows = [
        record for record in records if record.retry_count > 0
    ]
    recovery_workflows = [
        record for record in records if record.recovery_attempts > 0
    ]
    completed_recovery = [
        record
        for record in completed
        if record.recovery_attempts > 0
    ]
    failed_recovery = [
        record for record in failed if record.recovery_attempts > 0
    ]
    unresolved_recovery = [
        record for record in unresolved if record.recovery_attempts > 0
    ]
    resolved_recovery_count = len(completed_recovery) + len(failed_recovery)

    failure_stages = Counter(record.failed_node for record in failed)
    failure_stage_distribution = [
        WorkflowFailureStageMetric(
            failed_node=failed_node,
            workflow_count=count,
            share=count / len(failed),
        )
        for failed_node, count in sorted(
            failure_stages.items(),
            key=lambda item: (item[0] is None, item[0] or ""),
        )
    ]

    workflow_count = len(records)
    return WorkflowMetricsResult(
        workflow_count=workflow_count,
        completed_count=len(completed),
        failed_count=len(failed),
        unresolved_count=len(unresolved),
        resolved_count=resolved_count,
        workflow_success_rate=_rate(len(completed), resolved_count),
        workflow_failure_rate=_rate(len(failed), resolved_count),
        completion_rate=_rate(len(completed), workflow_count),
        completed_duration_count=len(durations),
        average_completed_duration_seconds=(
            fmean(durations) if durations else None
        ),
        median_completed_duration_seconds=(
            float(median(durations)) if durations else None
        ),
        workflows_with_retries=len(retrying_workflows),
        total_retry_attempts=sum(record.retry_count for record in records),
        retry_frequency=_rate(len(retrying_workflows), workflow_count),
        workflows_with_recovery_attempts=len(recovery_workflows),
        total_recovery_attempts=sum(
            record.recovery_attempts for record in records
        ),
        recovery_frequency=_rate(len(recovery_workflows), workflow_count),
        completed_recovery_workflows=len(completed_recovery),
        failed_recovery_workflows=len(failed_recovery),
        unresolved_recovery_workflows=len(unresolved_recovery),
        resolved_recovery_workflows=resolved_recovery_count,
        recovery_success_rate=_rate(
            len(completed_recovery),
            resolved_recovery_count,
        ),
        failure_stage_distribution=failure_stage_distribution,
    )
