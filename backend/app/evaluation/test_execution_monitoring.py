"""Deterministic tests for node execution monitoring aggregates."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.db.models.workflow_node_execution_event import (
    WorkflowNodeExecutionEvent,
)
from app.evaluation.execution_monitoring import (
    ExecutionMonitoringAggregate,
    aggregate_node_executions,
)


def _event(
    node: str,
    status: str = "succeeded",
    duration: float | None = 10.0,
) -> dict:
    return {
        "node_name": node,
        "status": status,
        "duration_ms": duration,
    }


def test_empty_execution_dataset_has_empty_summaries_and_no_durations():
    result = aggregate_node_executions([])

    assert result.execution_count == 0
    assert result.successful_executions == 0
    assert result.failed_executions == 0
    assert result.average_duration_ms is None
    assert result.median_duration_ms is None
    assert result.minimum_duration_ms is None
    assert result.maximum_duration_ms is None
    assert result.by_node == []
    assert result.failure_distribution_by_node == []


def test_node_and_overall_duration_summaries_use_available_measurements():
    result = aggregate_node_executions(
        [
            _event("analytics", duration=10.0),
            _event("analytics", duration=20.0),
            _event("analytics", "failed", duration=100.0),
            _event("response", duration=None),
        ]
    )

    assert result.execution_count == 4
    assert result.successful_executions == 3
    assert result.failed_executions == 1
    assert result.measured_duration_count == 3
    assert result.average_duration_ms == pytest.approx(130 / 3)
    assert result.median_duration_ms == 20.0
    assert result.minimum_duration_ms == 10.0
    assert result.maximum_duration_ms == 100.0

    analytics = next(item for item in result.by_node if item.node_name == "analytics")
    response = next(item for item in result.by_node if item.node_name == "response")
    assert analytics.execution_count == 3
    assert analytics.failed_executions == 1
    assert analytics.average_duration_ms == pytest.approx(130 / 3)
    assert response.execution_count == 1
    assert response.measured_duration_count == 0
    assert response.average_duration_ms is None


def test_failure_distribution_is_grouped_by_node_and_deterministic():
    result = aggregate_node_executions(
        [
            _event("zeta", "failed", 12),
            _event("alpha", "failed", 15),
            _event("alpha", "failed", 20),
            _event("response", "succeeded", 5),
        ]
    )

    assert [
        (item.node_name, item.failed_execution_count, item.share)
        for item in result.failure_distribution_by_node
    ] == [
        ("alpha", 2, pytest.approx(2 / 3)),
        ("zeta", 1, pytest.approx(1 / 3)),
    ]


def test_incomplete_measurements_are_excluded_but_events_are_counted():
    result = aggregate_node_executions(
        [
            _event("analytics", duration=None),
            _event("response", duration=5),
        ]
    )

    assert result.execution_count == 2
    assert result.measured_duration_count == 1
    assert result.average_duration_ms == 5.0


def test_invalid_events_and_negative_durations_are_rejected():
    with pytest.raises(ValidationError):
        aggregate_node_executions([_event("analytics", duration=-0.1)])
    with pytest.raises(ValidationError):
        aggregate_node_executions([_event("", duration=1)])
    with pytest.raises(ValidationError):
        aggregate_node_executions([_event("analytics", "unknown", 1)])
    with pytest.raises(TypeError, match="list"):
        aggregate_node_executions(())


def test_actual_node_event_model_is_supported():
    event = WorkflowNodeExecutionEvent(
        node_name="orchestrator",
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        duration_ms=2.0,
        status="succeeded",
    )

    result = aggregate_node_executions([event])
    assert result.execution_count == 1
    assert result.by_node[0].node_name == "orchestrator"


def test_execution_aggregate_model_rejects_inconsistent_outcomes():
    valid = aggregate_node_executions([_event("analytics")])
    invalid = {
        **valid.model_dump(),
        "failed_executions": 1,
    }

    with pytest.raises(ValidationError, match="outcome counts"):
        ExecutionMonitoringAggregate.model_validate(invalid)

