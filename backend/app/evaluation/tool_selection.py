"""Deterministic evaluation of AXIS's explicit Python tool invocations."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.evaluation.models import CheckCategory, CheckResult

_MAX_TOOL_NAME_LENGTH = 200
_MAX_METADATA_ITEMS = 16
_MAX_METADATA_KEY_LENGTH = 64
_MAX_METADATA_TEXT_LENGTH = 256
_SENSITIVE_METADATA_KEY_PARTS = (
    "api_key",
    "apikey",
    "password",
    "secret",
    "token",
    "credential",
    "authorization",
    "document_text",
    "raw_data",
    "dataframe",
    "model",
    "payload",
)


class ExpectedCallDisposition(str, Enum):
    """Whether an operation should run in the current evaluation case."""

    REQUIRED = "required"
    SKIPPED = "skipped"
    INAPPLICABLE = "inapplicable"


class ToolExecutionStatus(str, Enum):
    """Known execution outcome for an attempted tool invocation."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class _BoundedMetadataModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict,
        max_length=_MAX_METADATA_ITEMS,
    )

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls,
        metadata: dict[str, str | int | float | bool | None],
    ) -> dict[str, str | int | float | bool | None]:
        for key, value in metadata.items():
            lowered_key = key.lower()
            if (
                not key.strip()
                or len(key) > _MAX_METADATA_KEY_LENGTH
                or any(part in lowered_key for part in _SENSITIVE_METADATA_KEY_PARTS)
            ):
                raise ValueError(
                    "Metadata keys must be short, non-sensitive diagnostic labels."
                )
            if isinstance(value, str) and len(value) > _MAX_METADATA_TEXT_LENGTH:
                raise ValueError("Metadata text values must be bounded.")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Metadata numeric values must be finite.")
        return metadata


def _validate_tool_name(value: str) -> str:
    components = value.split(".")
    if (
        not value.strip()
        or value != value.strip()
        or len(value) > _MAX_TOOL_NAME_LENGTH
        or len(components) < 2
        or any(not component.isidentifier() for component in components)
    ):
        raise ValueError(
            "Tool names must be non-empty, bounded, module-qualified names."
        )
    return value


class ToolCallEvent(_BoundedMetadataModel):
    """One observed call-site event; failed attempts remain selections."""

    tool_name: str = Field(min_length=1, max_length=_MAX_TOOL_NAME_LENGTH)
    attempted: bool = True
    execution_status: ToolExecutionStatus = ToolExecutionStatus.UNKNOWN
    attempt_id: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("tool_name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _validate_tool_name(value)

    @model_validator(mode="after")
    def validate_attempt_outcome(self) -> ToolCallEvent:
        if not self.attempted and self.execution_status != ToolExecutionStatus.UNKNOWN:
            raise ValueError(
                "A call that was not attempted cannot have an execution outcome."
            )
        return self


class ExpectedToolCall(BaseModel):
    """Expected operation with optional acceptable tool-name alternatives."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1, max_length=_MAX_TOOL_NAME_LENGTH)
    alternatives: list[str] = Field(default_factory=list, max_length=16)
    disposition: ExpectedCallDisposition = ExpectedCallDisposition.REQUIRED
    reason: str | None = Field(default=None, max_length=256)

    @field_validator("tool_name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _validate_tool_name(value)

    @field_validator("alternatives")
    @classmethod
    def validate_alternatives(cls, values: list[str]) -> list[str]:
        validated = [_validate_tool_name(value) for value in values]
        if len(validated) != len(set(validated)):
            raise ValueError("Alternative tool names must be unique.")
        return validated

    @model_validator(mode="after")
    def validate_disposition(self) -> ExpectedToolCall:
        if self.tool_name in self.alternatives:
            raise ValueError(
                "The primary tool name cannot also be an alternative."
            )
        if (
            self.disposition != ExpectedCallDisposition.REQUIRED
            and self.alternatives
        ):
            raise ValueError(
                "Skipped or inapplicable operations cannot have alternatives."
            )
        if self.reason is not None and len(self.reason) > 256:
            raise ValueError("Disposition reasons must be bounded.")
        return self

    @property
    def accepted_tool_names(self) -> frozenset[str]:
        return frozenset((self.tool_name, *self.alternatives))


class ToolSelectionCase(BaseModel):
    """Ground-truth expectations and call-site events for one task."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=500)
    expected_tool_calls: list[ExpectedToolCall] = Field(
        default_factory=list,
        max_length=500,
    )
    observed_tool_calls: list[ToolCallEvent] = Field(
        default_factory=list,
        max_length=500,
    )
    order_sensitive: bool = True
    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict,
        max_length=_MAX_METADATA_ITEMS,
    )

    @field_validator("metadata")
    @classmethod
    def validate_metadata(
        cls,
        metadata: dict[str, str | int | float | bool | None],
    ) -> dict[str, str | int | float | bool | None]:
        return _BoundedMetadataModel.validate_metadata(metadata)


class MatchedToolCall(BaseModel):
    """One-to-one expected/observed match with source sequence positions."""

    expected_index: int = Field(ge=0)
    observed_index: int = Field(ge=0)
    expected_tool_name: str
    observed_tool_name: str


class ToolSelectionMetrics(BaseModel):
    """Selection counts and execution outcomes for one case."""

    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)
    exact_match: bool
    expected_call_count: int = Field(ge=0)
    observed_call_count: int = Field(ge=0)
    order_sensitive: bool
    order_correct: bool | None
    execution_successes: int = Field(ge=0)
    execution_failures: int = Field(ge=0)
    execution_outcomes_unknown: int = Field(ge=0)
    execution_success_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class ToolSelectionEvaluationResult(BaseModel):
    """Transparent evaluation result for a single tool-selection case."""

    case_id: str
    description: str
    metrics: ToolSelectionMetrics
    expected_tool_calls: list[ExpectedToolCall]
    observed_tool_calls: list[ToolCallEvent]
    matched_calls: list[MatchedToolCall]
    missing_calls: list[ExpectedToolCall]
    unexpected_calls: list[ToolCallEvent]
    checks: list[CheckResult]


class ToolSelectionMicroMetrics(BaseModel):
    """Pooled counts and rates across all cases."""

    case_count: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)
    exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    order_sensitive_case_count: int = Field(ge=0)
    order_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    execution_successes: int = Field(ge=0)
    execution_failures: int = Field(ge=0)
    execution_outcomes_unknown: int = Field(ge=0)
    execution_success_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class ToolSelectionMacroMetrics(BaseModel):
    """Unweighted means of per-case rates."""

    case_count: int = Field(ge=0)
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1_score: float | None = Field(default=None, ge=0.0, le=1.0)
    exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    order_sensitive_case_count: int = Field(ge=0)
    order_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    cases_with_known_execution_outcomes: int = Field(ge=0)
    execution_success_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class ToolSelectionAggregateResult(BaseModel):
    """Per-case outcomes plus pooled micro and per-case macro metrics."""

    case_results: list[ToolSelectionEvaluationResult]
    micro: ToolSelectionMicroMetrics
    macro: ToolSelectionMacroMetrics


def _ratio(numerator: int, denominator: int) -> float:
    """Return zero for undefined precision/recall denominators."""

    return numerator / denominator if denominator else 0.0


def _f1_score(precision: float, recall: float) -> float:
    return (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def _maximum_multiset_matching(
    expected: list[ExpectedToolCall],
    observed: list[ToolCallEvent],
) -> list[tuple[int, int]]:
    """Find a maximum one-to-one match independent of call order."""

    observed_to_expected = [-1] * len(observed)

    def assign(expected_index: int, visited: set[int]) -> bool:
        accepted = expected[expected_index].accepted_tool_names
        for observed_index, event in enumerate(observed):
            if (
                observed_index in visited
                or event.tool_name not in accepted
            ):
                continue
            visited.add(observed_index)
            previous_expected = observed_to_expected[observed_index]
            if previous_expected == -1 or assign(previous_expected, visited):
                observed_to_expected[observed_index] = expected_index
                return True
        return False

    for expected_index in range(len(expected)):
        assign(expected_index, set())

    return [
        (expected_index, observed_index)
        for observed_index, expected_index in enumerate(observed_to_expected)
        if expected_index != -1
    ]


def _ordered_match_count(
    expected: list[ExpectedToolCall],
    observed: list[ToolCallEvent],
) -> int:
    """Return the longest order-preserving match count."""

    rows = len(expected)
    columns = len(observed)
    matrix = [[0] * (columns + 1) for _ in range(rows + 1)]

    for expected_index in range(rows - 1, -1, -1):
        accepted = expected[expected_index].accepted_tool_names
        for observed_index in range(columns - 1, -1, -1):
            if observed[observed_index].tool_name in accepted:
                matrix[expected_index][observed_index] = (
                    1 + matrix[expected_index + 1][observed_index + 1]
                )
            else:
                matrix[expected_index][observed_index] = max(
                    matrix[expected_index + 1][observed_index],
                    matrix[expected_index][observed_index + 1],
                )
    return matrix[0][0]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_tool_selection_case(
    case: ToolSelectionCase | dict[str, Any],
) -> ToolSelectionEvaluationResult:
    """Evaluate one case using attempted calls, including failed attempts."""

    validated_case = ToolSelectionCase.model_validate(case)
    expected = [
        call
        for call in validated_case.expected_tool_calls
        if call.disposition == ExpectedCallDisposition.REQUIRED
    ]
    attempted = [
        call for call in validated_case.observed_tool_calls if call.attempted
    ]

    pairs = _maximum_multiset_matching(expected, attempted)
    matched_expected = {expected_index for expected_index, _ in pairs}
    matched_observed = {observed_index for _, observed_index in pairs}

    true_positives = len(pairs)
    false_positives = len(attempted) - true_positives
    false_negatives = len(expected) - true_positives
    precision = _ratio(true_positives, len(attempted))
    recall = _ratio(true_positives, len(expected))
    f1 = _f1_score(precision, recall)

    order_correct: bool | None = None
    if validated_case.order_sensitive:
        order_correct = (
            _ordered_match_count(expected, attempted) == true_positives
        )

    exact_match = (
        false_positives == 0
        and false_negatives == 0
        and (order_correct is not False)
    )

    successes = sum(
        call.execution_status == ToolExecutionStatus.SUCCEEDED
        for call in attempted
    )
    failures = sum(
        call.execution_status == ToolExecutionStatus.FAILED
        for call in attempted
    )
    unknown = sum(
        call.execution_status == ToolExecutionStatus.UNKNOWN
        for call in attempted
    )
    known_outcomes = successes + failures
    execution_success_rate = (
        successes / known_outcomes if known_outcomes else None
    )

    missing_calls = [
        call
        for expected_index, call in enumerate(expected)
        if expected_index not in matched_expected
    ]
    unexpected_calls = [
        call
        for observed_index, call in enumerate(attempted)
        if observed_index not in matched_observed
    ]
    matched_calls = [
        MatchedToolCall(
            expected_index=expected_index,
            observed_index=observed_index,
            expected_tool_name=expected[expected_index].tool_name,
            observed_tool_name=attempted[observed_index].tool_name,
        )
        for expected_index, observed_index in pairs
    ]

    checks = [
        CheckResult(
            name="tool_selection_exact_match",
            passed=exact_match,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "Observed tool calls match the expected calls."
                if exact_match
                else "Observed and expected tool calls differ."
            ),
            expected=[call.model_dump(mode="json") for call in expected],
            actual=[call.model_dump(mode="json") for call in attempted],
        ),
        CheckResult(
            name="no_missing_tool_calls",
            passed=false_negatives == 0,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "All required tool calls were observed."
                if false_negatives == 0
                else "One or more required tool calls were not observed."
            ),
            expected=len(expected),
            actual=true_positives,
        ),
        CheckResult(
            name="no_unexpected_tool_calls",
            passed=false_positives == 0,
            category=CheckCategory.DETERMINISTIC,
            message=(
                "No unexpected tool calls were observed."
                if false_positives == 0
                else "One or more unexpected tool calls were observed."
            ),
            expected=0,
            actual=false_positives,
        ),
    ]
    if order_correct is not None:
        checks.append(
            CheckResult(
                name="tool_call_order_correct",
                passed=order_correct,
                category=CheckCategory.DETERMINISTIC,
                message=(
                    "Matched tool calls preserve the expected order."
                    if order_correct
                    else "Matched tool calls do not preserve the expected order."
                ),
                expected=[call.tool_name for call in expected],
                actual=[call.tool_name for call in attempted],
            )
        )

    return ToolSelectionEvaluationResult(
        case_id=validated_case.case_id,
        description=validated_case.description,
        metrics=ToolSelectionMetrics(
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            precision=precision,
            recall=recall,
            f1_score=f1,
            exact_match=exact_match,
            expected_call_count=len(expected),
            observed_call_count=len(attempted),
            order_sensitive=validated_case.order_sensitive,
            order_correct=order_correct,
            execution_successes=successes,
            execution_failures=failures,
            execution_outcomes_unknown=unknown,
            execution_success_rate=execution_success_rate,
        ),
        expected_tool_calls=validated_case.expected_tool_calls,
        observed_tool_calls=validated_case.observed_tool_calls,
        matched_calls=matched_calls,
        missing_calls=missing_calls,
        unexpected_calls=unexpected_calls,
        checks=checks,
    )


def evaluate_tool_selection_cases(
    cases: list[ToolSelectionCase | dict[str, Any]],
) -> ToolSelectionAggregateResult:
    """Evaluate cases and report pooled micro and unweighted macro metrics."""

    validated_cases = [ToolSelectionCase.model_validate(case) for case in cases]
    case_ids = [case.case_id for case in validated_cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Tool-selection case identifiers must be unique.")

    results = [
        evaluate_tool_selection_case(case) for case in validated_cases
    ]
    case_metrics = [result.metrics for result in results]

    true_positives = sum(metric.true_positives for metric in case_metrics)
    false_positives = sum(metric.false_positives for metric in case_metrics)
    false_negatives = sum(metric.false_negatives for metric in case_metrics)
    micro_precision = _ratio(
        true_positives,
        true_positives + false_positives,
    )
    micro_recall = _ratio(
        true_positives,
        true_positives + false_negatives,
    )
    known_successes = sum(
        metric.execution_successes for metric in case_metrics
    )
    known_failures = sum(
        metric.execution_failures for metric in case_metrics
    )
    order_metrics = [
        metric.order_correct
        for metric in case_metrics
        if metric.order_sensitive
    ]
    defined_case_success_rates = [
        metric.execution_success_rate
        for metric in case_metrics
        if metric.execution_success_rate is not None
    ]

    micro = ToolSelectionMicroMetrics(
        case_count=len(results),
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=micro_precision,
        recall=micro_recall,
        f1_score=_f1_score(micro_precision, micro_recall),
        exact_match_rate=(
            _mean([float(metric.exact_match) for metric in case_metrics])
        ),
        order_sensitive_case_count=len(order_metrics),
        order_accuracy=(
            _mean([float(value) for value in order_metrics])
            if order_metrics
            else None
        ),
        execution_successes=known_successes,
        execution_failures=known_failures,
        execution_outcomes_unknown=sum(
            metric.execution_outcomes_unknown for metric in case_metrics
        ),
        execution_success_rate=(
            known_successes / (known_successes + known_failures)
            if known_successes + known_failures
            else None
        ),
    )
    macro = ToolSelectionMacroMetrics(
        case_count=len(results),
        precision=_mean([metric.precision for metric in case_metrics]),
        recall=_mean([metric.recall for metric in case_metrics]),
        f1_score=_mean([metric.f1_score for metric in case_metrics]),
        exact_match_rate=micro.exact_match_rate,
        order_sensitive_case_count=len(order_metrics),
        order_accuracy=micro.order_accuracy,
        cases_with_known_execution_outcomes=len(defined_case_success_rates),
        execution_success_rate=_mean(defined_case_success_rates),
    )

    return ToolSelectionAggregateResult(
        case_results=results,
        micro=micro,
        macro=macro,
    )
