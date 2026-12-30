"""Synthetic, deterministic tests for workflow success metrics."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.db.models.workflow_execution import WorkflowExecution
from app.evaluation.workflow_metrics import (
    WorkflowMetricsResult,
    evaluate_workflow_metrics,
)
from app.schemas.workflow import WorkflowStatus

_START = datetime(2026, 1, 1, tzinfo=UTC)


def _workflow(
    status: WorkflowStatus,
    *,
    retry_count: int = 0,
    recovery_attempts: int = 0,
    failed_node: str | None = None,
    duration_seconds: int | None = None,
    started_at: datetime | None = _START,
    completed_at: datetime | None = None,
) -> dict:
    if status == WorkflowStatus.COMPLETED and duration_seconds is not None:
        completed_at = started_at + timedelta(seconds=duration_seconds)
    return {
        "status": status.value,
        "retry_count": retry_count,
        "recovery_attempts": recovery_attempts,
        "failed_node": failed_node,
        "started_at": started_at,
        "completed_at": completed_at,
    }


def _stage(result, failed_node: str | None):
    return next(
        item
        for item in result.failure_stage_distribution
        if item.failed_node == failed_node
    )


def test_empty_dataset_returns_none_rates_and_durations():
    result = evaluate_workflow_metrics([])

    assert result.workflow_count == 0
    assert result.resolved_count == 0
    assert result.workflow_success_rate is None
    assert result.workflow_failure_rate is None
    assert result.completion_rate is None
    assert result.average_completed_duration_seconds is None
    assert result.median_completed_duration_seconds is None
    assert result.retry_frequency is None
    assert result.recovery_frequency is None
    assert result.recovery_success_rate is None
    assert result.failure_stage_distribution == []


def test_only_completed_workflows_have_complete_outcome_and_duration_metrics():
    result = evaluate_workflow_metrics(
        [
            _workflow(WorkflowStatus.COMPLETED, duration_seconds=10),
            _workflow(WorkflowStatus.COMPLETED, duration_seconds=30),
        ]
    )

    assert result.workflow_success_rate == 1.0
    assert result.workflow_failure_rate == 0.0
    assert result.completion_rate == 1.0
    assert result.average_completed_duration_seconds == 20.0
    assert result.median_completed_duration_seconds == 20.0
    assert result.completed_duration_count == 2
    assert result.failure_stage_distribution == []


def test_only_failed_workflows_are_failed_and_have_failure_stage_distribution():
    result = evaluate_workflow_metrics(
        [
            _workflow(WorkflowStatus.FAILED, failed_node="retrieval"),
            _workflow(WorkflowStatus.FAILED, failed_node="planning"),
            _workflow(WorkflowStatus.FAILED, failed_node="planning"),
        ]
    )

    assert result.workflow_success_rate == 0.0
    assert result.workflow_failure_rate == 1.0
    assert result.completion_rate == 0.0
    assert result.average_completed_duration_seconds is None
    assert len(result.failure_stage_distribution) == 2
    assert _stage(result, "planning").workflow_count == 2
    assert _stage(result, "planning").share == pytest.approx(2 / 3)
    assert _stage(result, "retrieval").workflow_count == 1
    assert _stage(result, "retrieval").share == pytest.approx(1 / 3)


def test_mixed_statuses_use_only_completed_and_failed_as_resolved():
    result = evaluate_workflow_metrics(
        [
            _workflow(WorkflowStatus.COMPLETED, duration_seconds=8),
            _workflow(WorkflowStatus.FAILED, failed_node="analysis"),
            _workflow(WorkflowStatus.INTERRUPTED),
            _workflow(WorkflowStatus.PENDING),
            _workflow(WorkflowStatus.RUNNING),
            _workflow(WorkflowStatus.RETRYING),
        ]
    )

    assert result.workflow_count == 6
    assert result.completed_count == 1
    assert result.failed_count == 1
    assert result.unresolved_count == 4
    assert result.resolved_count == 2
    assert result.workflow_success_rate == 0.5
    assert result.workflow_failure_rate == 0.5
    assert result.completion_rate == pytest.approx(1 / 6)


def test_interrupted_workflows_are_unresolved_not_failed():
    result = evaluate_workflow_metrics(
        [_workflow(WorkflowStatus.INTERRUPTED, recovery_attempts=1)]
    )

    assert result.failed_count == 0
    assert result.unresolved_count == 1
    assert result.workflow_failure_rate is None
    assert result.recovery_success_rate is None
    assert result.unresolved_recovery_workflows == 1


def test_recovery_success_excludes_unresolved_recovery_attempts():
    result = evaluate_workflow_metrics(
        [
            _workflow(
                WorkflowStatus.COMPLETED,
                recovery_attempts=2,
                duration_seconds=15,
            ),
            _workflow(
                WorkflowStatus.FAILED,
                recovery_attempts=1,
                failed_node="recovery",
            ),
            _workflow(WorkflowStatus.INTERRUPTED, recovery_attempts=3),
            _workflow(WorkflowStatus.COMPLETED, duration_seconds=5),
        ]
    )

    assert result.workflows_with_recovery_attempts == 3
    assert result.total_recovery_attempts == 6
    assert result.recovery_frequency == 0.75
    assert result.completed_recovery_workflows == 1
    assert result.failed_recovery_workflows == 1
    assert result.resolved_recovery_workflows == 2
    assert result.unresolved_recovery_workflows == 1
    assert result.recovery_success_rate == 0.5


def test_retry_and_recovery_frequency_count_workflows_not_attempts():
    result = evaluate_workflow_metrics(
        [
            _workflow(WorkflowStatus.PENDING),
            _workflow(
                WorkflowStatus.RETRYING,
                retry_count=4,
                recovery_attempts=2,
            ),
            _workflow(
                WorkflowStatus.COMPLETED,
                retry_count=1,
                recovery_attempts=3,
                duration_seconds=4,
            ),
        ]
    )

    assert result.workflows_with_retries == 2
    assert result.total_retry_attempts == 5
    assert result.retry_frequency == pytest.approx(2 / 3)
    assert result.workflows_with_recovery_attempts == 2
    assert result.total_recovery_attempts == 5
    assert result.recovery_frequency == pytest.approx(2 / 3)


def test_missing_failure_stages_are_counted_in_a_stable_unknown_bucket():
    result = evaluate_workflow_metrics(
        [
            _workflow(WorkflowStatus.FAILED),
            _workflow(WorkflowStatus.FAILED, failed_node=""),
            _workflow(WorkflowStatus.FAILED, failed_node="worker"),
        ]
    )

    assert result.failed_count == 3
    assert len(result.failure_stage_distribution) == 2
    assert _stage(result, None).workflow_count == 2
    assert _stage(result, None).share == pytest.approx(2 / 3)
    assert _stage(result, "worker").workflow_count == 1


@pytest.mark.parametrize(
    "record",
    [
        _workflow(WorkflowStatus.COMPLETED, started_at=None),
        _workflow(WorkflowStatus.COMPLETED, completed_at=None),
        {
            **_workflow(WorkflowStatus.COMPLETED, duration_seconds=1),
            "completed_at": _START - timedelta(seconds=1),
        },
    ],
)
def test_completed_workflows_require_valid_duration_timestamps(record):
    with pytest.raises(ValidationError):
        evaluate_workflow_metrics([record])


def test_incomplete_workflow_can_have_missing_duration_timestamps():
    result = evaluate_workflow_metrics(
        [
            _workflow(
                WorkflowStatus.INTERRUPTED,
                started_at=None,
                completed_at=None,
            )
        ]
    )

    assert result.unresolved_count == 1
    assert result.completed_duration_count == 0


@pytest.mark.parametrize(
    "field",
    ["retry_count", "recovery_attempts"],
)
def test_negative_attempt_counters_are_rejected(field):
    record = _workflow(WorkflowStatus.FAILED)
    record[field] = -1
    with pytest.raises(ValidationError):
        evaluate_workflow_metrics([record])


def test_actual_workflow_model_and_enum_status_are_supported():
    workflow = WorkflowExecution(
        status=WorkflowStatus.COMPLETED.value,
        retry_count=0,
        recovery_attempts=0,
        failed_node=None,
        started_at=_START,
        completed_at=_START + timedelta(seconds=12),
    )
    result = evaluate_workflow_metrics([workflow])

    assert result.completed_count == 1
    assert result.average_completed_duration_seconds == 12.0


def test_aggregate_is_privacy_safe_and_ignores_unneeded_record_fields():
    result = evaluate_workflow_metrics(
        [
            {
                **_workflow(
                    WorkflowStatus.FAILED,
                    failed_node="node",
                ),
                "user_id": "private-user",
                "original_input": {"prompt": "private input"},
                "final_response": "private response",
                "last_error": "private raw error",
            }
        ]
    )
    serialized = result.model_dump()

    assert "user_id" not in serialized
    assert "original_input" not in serialized
    assert "final_response" not in serialized
    assert "last_error" not in serialized


def test_aggregate_result_validation_rejects_inconsistent_counts():
    valid_result = evaluate_workflow_metrics(
        [_workflow(WorkflowStatus.COMPLETED, duration_seconds=1)]
    )
    invalid_result = {
        **valid_result.model_dump(),
        "failed_count": 1,
    }

    with pytest.raises(ValidationError, match="outcome counts"):
        WorkflowMetricsResult.model_validate(invalid_result)


def test_invalid_status_and_non_list_input_are_rejected():
    with pytest.raises(ValidationError):
        evaluate_workflow_metrics(
            [
                {
                    **_workflow(WorkflowStatus.PENDING),
                    "status": "UNKNOWN",
                }
            ]
        )
    with pytest.raises(TypeError, match="list"):
        evaluate_workflow_metrics(())

