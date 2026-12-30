"""Deterministic aggregation of persisted LangGraph node execution events."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean, median
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class NodeExecutionRecord(BaseModel):
    """Privacy-minimal projection of one measured node invocation."""

    model_config = ConfigDict(from_attributes=True, extra="ignore")

    node_name: str = Field(min_length=1, max_length=64)
    status: Literal["succeeded", "failed"]
    duration_ms: float | None = Field(default=None, ge=0.0, strict=True)

    @field_validator("node_name")
    @classmethod
    def validate_node_name(cls, node_name: str) -> str:
        if not node_name.strip() or node_name != node_name.strip():
            raise ValueError("Node names must be non-empty and trimmed.")
        return node_name


class NodePerformanceSummary(BaseModel):
    """Counts and measured-duration statistics for one node."""

    model_config = ConfigDict(extra="forbid")

    node_name: str
    execution_count: int = Field(ge=0)
    successful_executions: int = Field(ge=0)
    failed_executions: int = Field(ge=0)
    measured_duration_count: int = Field(ge=0)
    average_duration_ms: float | None = Field(default=None, ge=0.0)
    median_duration_ms: float | None = Field(default=None, ge=0.0)
    minimum_duration_ms: float | None = Field(default=None, ge=0.0)
    maximum_duration_ms: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_summary_counts(self) -> NodePerformanceSummary:
        if self.successful_executions + self.failed_executions != self.execution_count:
            raise ValueError("Node outcome counts must sum to execution_count.")
        if self.measured_duration_count > self.execution_count:
            raise ValueError("Measured durations cannot exceed execution_count.")
        return self


class NodeFailureDistribution(BaseModel):
    """Failed invocation count and share for one node."""

    model_config = ConfigDict(extra="forbid")

    node_name: str
    failed_execution_count: int = Field(ge=1)
    share: float = Field(ge=0.0, le=1.0)


class ExecutionMonitoringAggregate(BaseModel):
    """Overall and per-node execution metrics with coverage counts."""

    model_config = ConfigDict(extra="forbid")

    execution_count: int = Field(ge=0)
    successful_executions: int = Field(ge=0)
    failed_executions: int = Field(ge=0)
    measured_duration_count: int = Field(ge=0)
    average_duration_ms: float | None = Field(default=None, ge=0.0)
    median_duration_ms: float | None = Field(default=None, ge=0.0)
    minimum_duration_ms: float | None = Field(default=None, ge=0.0)
    maximum_duration_ms: float | None = Field(default=None, ge=0.0)
    by_node: list[NodePerformanceSummary]
    failure_distribution_by_node: list[NodeFailureDistribution]

    @model_validator(mode="after")
    def validate_aggregate_counts(self) -> ExecutionMonitoringAggregate:
        if self.successful_executions + self.failed_executions != self.execution_count:
            raise ValueError("Execution outcome counts must sum to execution_count.")
        if self.measured_duration_count > self.execution_count:
            raise ValueError("Measured durations cannot exceed execution_count.")
        if sum(item.execution_count for item in self.by_node) != self.execution_count:
            raise ValueError("Per-node execution counts must sum to execution_count.")
        if (
            sum(
                item.failed_execution_count
                for item in self.failure_distribution_by_node
            )
            != self.failed_executions
        ):
            raise ValueError(
                "Per-node failure counts must sum to failed_executions."
            )
        return self


def _duration_metrics(
    durations: list[float],
) -> dict[str, float | int | None]:
    return {
        "measured_duration_count": len(durations),
        "average_duration_ms": fmean(durations) if durations else None,
        "median_duration_ms": float(median(durations)) if durations else None,
        "minimum_duration_ms": min(durations) if durations else None,
        "maximum_duration_ms": max(durations) if durations else None,
    }


def aggregate_node_executions(
    events: list[NodeExecutionRecord | dict[str, Any] | object],
) -> ExecutionMonitoringAggregate:
    """Aggregate node outcomes and available measured duration values."""

    if not isinstance(events, list):
        raise TypeError("Node execution events must be provided as a list.")

    records = [
        NodeExecutionRecord.model_validate(event, from_attributes=True)
        for event in events
    ]
    grouped: dict[str, list[NodeExecutionRecord]] = defaultdict(list)
    for record in records:
        grouped[record.node_name].append(record)

    summaries: list[NodePerformanceSummary] = []
    failure_distribution: list[NodeFailureDistribution] = []
    total_failures = sum(record.status == "failed" for record in records)

    for node_name in sorted(grouped):
        node_records = grouped[node_name]
        durations = [
            record.duration_ms
            for record in node_records
            if record.duration_ms is not None
        ]
        failures = sum(record.status == "failed" for record in node_records)
        summaries.append(
            NodePerformanceSummary(
                node_name=node_name,
                execution_count=len(node_records),
                successful_executions=sum(
                    record.status == "succeeded" for record in node_records
                ),
                failed_executions=failures,
                **_duration_metrics(durations),
            )
        )
        if failures:
            failure_distribution.append(
                NodeFailureDistribution(
                    node_name=node_name,
                    failed_execution_count=failures,
                    share=failures / total_failures,
                )
            )

    durations = [
        record.duration_ms
        for record in records
        if record.duration_ms is not None
    ]
    return ExecutionMonitoringAggregate(
        execution_count=len(records),
        successful_executions=sum(
            record.status == "succeeded" for record in records
        ),
        failed_executions=total_failures,
        **_duration_metrics(durations),
        by_node=summaries,
        failure_distribution_by_node=failure_distribution,
    )
