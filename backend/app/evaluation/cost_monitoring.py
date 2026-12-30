"""Provider-usage aggregation and caller-priced cost estimates."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class LLMUsageRecord(BaseModel):
    """Validated, content-free projection of one logical LLM usage event."""

    model_config = ConfigDict(from_attributes=True, extra="ignore")

    model_name: str = Field(min_length=1, max_length=200)
    operation_type: str = Field(min_length=1, max_length=32)
    success: bool = Field(strict=True)
    attempt_count: int = Field(ge=1, strict=True)
    duration_ms: float | None = Field(default=None, ge=0.0, strict=True)
    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)
    total_tokens: int | None = Field(default=None, ge=0, strict=True)
    cached_content_tokens: int | None = Field(default=None, ge=0, strict=True)
    thoughts_tokens: int | None = Field(default=None, ge=0, strict=True)
    tool_use_prompt_tokens: int | None = Field(default=None, ge=0, strict=True)

    @field_validator("model_name", "operation_type")
    @classmethod
    def validate_labels(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("Monitoring labels must be non-empty and trimmed.")
        return value


class ModelPricing(BaseModel):
    """Caller-supplied USD rates per one million provider-reported tokens."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1, max_length=200)
    input_usd_per_million_tokens: float | None = Field(
        default=None,
        ge=0.0,
        strict=True,
    )
    output_usd_per_million_tokens: float | None = Field(
        default=None,
        ge=0.0,
        strict=True,
    )
    embedding_usd_per_million_tokens: float | None = Field(
        default=None,
        ge=0.0,
        strict=True,
    )

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, model_name: str) -> str:
        if not model_name.strip() or model_name != model_name.strip():
            raise ValueError("Pricing model name must be non-empty and trimmed.")
        return model_name

    @field_validator(
        "input_usd_per_million_tokens",
        "output_usd_per_million_tokens",
        "embedding_usd_per_million_tokens",
    )
    @classmethod
    def validate_finite_rates(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Pricing rates must be finite.")
        return value

    @model_validator(mode="after")
    def require_a_rate(self) -> ModelPricing:
        if all(
            rate is None
            for rate in (
                self.input_usd_per_million_tokens,
                self.output_usd_per_million_tokens,
                self.embedding_usd_per_million_tokens,
            )
        ):
            raise ValueError("At least one explicit pricing rate is required.")
        return self


class LLMUsageGroup(BaseModel):
    """Logical-request totals for a model or operation grouping."""

    model_config = ConfigDict(extra="forbid")

    group: str
    request_count: int = Field(ge=0)
    successful_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    requests_with_input_tokens: int = Field(ge=0)
    requests_with_output_tokens: int = Field(ge=0)
    requests_with_total_tokens: int = Field(ge=0)
    requests_with_latency: int = Field(ge=0)
    average_latency_ms: float | None = Field(default=None, ge=0.0)
    average_attempts_per_request: float | None = Field(default=None, ge=1.0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    requests_with_estimated_cost: int = Field(ge=0)


class LLMUsageAggregate(BaseModel):
    """Validated aggregate usage report with explicit measurement coverage."""

    model_config = ConfigDict(extra="forbid")

    total_logical_requests: int = Field(ge=0)
    successful_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    success_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    requests_with_input_tokens: int = Field(ge=0)
    requests_with_output_tokens: int = Field(ge=0)
    requests_with_total_tokens: int = Field(ge=0)
    requests_with_unavailable_token_metadata: int = Field(ge=0)
    requests_with_incomplete_token_metadata: int = Field(ge=0)
    average_latency_ms: float | None = Field(default=None, ge=0.0)
    requests_with_latency: int = Field(ge=0)
    average_attempts_per_request: float | None = Field(default=None, ge=1.0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    requests_with_estimated_cost: int = Field(ge=0)
    requests_without_estimated_cost: int = Field(ge=0)
    by_model: list[LLMUsageGroup]
    by_operation: list[LLMUsageGroup]

    @model_validator(mode="after")
    def validate_aggregate_counts(self) -> LLMUsageAggregate:
        if self.successful_requests + self.failed_requests != self.total_logical_requests:
            raise ValueError("Success and failure counts must sum to total requests.")
        if (
            self.requests_with_estimated_cost
            + self.requests_without_estimated_cost
            != self.total_logical_requests
        ):
            raise ValueError("Cost coverage counts must sum to total requests.")
        if self.requests_with_latency > self.total_logical_requests:
            raise ValueError("Latency coverage cannot exceed total requests.")
        return self


def _sum_known(values: list[int | None]) -> int | None:
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _estimate_request_cost(
    record: LLMUsageRecord,
    pricing: ModelPricing | None,
) -> float | None:
    if pricing is None:
        return None

    if record.operation_type == "embed_texts":
        if (
            record.input_tokens is None
            or pricing.embedding_usd_per_million_tokens is None
        ):
            return None
        return (
            record.input_tokens
            * pricing.embedding_usd_per_million_tokens
            / 1_000_000
        )

    if record.operation_type not in {
        "generate_text",
        "generate_structured_json",
    }:
        return None
    if (
        record.input_tokens is None
        or record.output_tokens is None
        or pricing.input_usd_per_million_tokens is None
        or pricing.output_usd_per_million_tokens is None
    ):
        return None
    return (
        record.input_tokens * pricing.input_usd_per_million_tokens
        + record.output_tokens * pricing.output_usd_per_million_tokens
    ) / 1_000_000


def _group_metrics(
    key: str,
    records: list[LLMUsageRecord],
    pricing_by_model: dict[str, ModelPricing],
) -> LLMUsageGroup:
    latencies = [
        record.duration_ms
        for record in records
        if record.duration_ms is not None
    ]
    costs = [
        cost
        for record in records
        if (
            cost := _estimate_request_cost(
                record,
                pricing_by_model.get(record.model_name),
            )
        )
        is not None
    ]
    return LLMUsageGroup(
        group=key,
        request_count=len(records),
        successful_requests=sum(record.success for record in records),
        failed_requests=sum(not record.success for record in records),
        input_tokens=_sum_known([record.input_tokens for record in records]),
        output_tokens=_sum_known([record.output_tokens for record in records]),
        total_tokens=_sum_known([record.total_tokens for record in records]),
        requests_with_input_tokens=sum(
            record.input_tokens is not None for record in records
        ),
        requests_with_output_tokens=sum(
            record.output_tokens is not None for record in records
        ),
        requests_with_total_tokens=sum(
            record.total_tokens is not None for record in records
        ),
        requests_with_latency=len(latencies),
        average_latency_ms=fmean(latencies) if latencies else None,
        average_attempts_per_request=(
            fmean([record.attempt_count for record in records])
            if records
            else None
        ),
        estimated_cost_usd=math.fsum(costs) if costs else None,
        requests_with_estimated_cost=len(costs),
    )


def aggregate_llm_usage(
    events: list[LLMUsageRecord | dict[str, Any] | object],
    *,
    pricing: list[ModelPricing | dict[str, Any]] | None = None,
) -> LLMUsageAggregate:
    """Aggregate logical request events and optionally estimate costs.

    Token totals sum only provider-reported values; per-field coverage counts
    make partial totals visible. Costs are estimates based solely on caller-
    supplied USD-per-million-token rates.
    """

    if not isinstance(events, list):
        raise TypeError("LLM usage events must be provided as a list.")
    if pricing is not None and not isinstance(pricing, list):
        raise TypeError("Pricing must be provided as a list.")

    records = [
        LLMUsageRecord.model_validate(event, from_attributes=True)
        for event in events
    ]
    pricing_records = [
        ModelPricing.model_validate(item) for item in (pricing or [])
    ]
    pricing_names = [item.model_name for item in pricing_records]
    if len(pricing_names) != len(set(pricing_names)):
        raise ValueError("Pricing entries must have unique model names.")
    pricing_by_model = {
        item.model_name: item for item in pricing_records
    }

    by_model: dict[str, list[LLMUsageRecord]] = defaultdict(list)
    by_operation: dict[str, list[LLMUsageRecord]] = defaultdict(list)
    for record in records:
        by_model[record.model_name].append(record)
        by_operation[record.operation_type].append(record)

    latencies = [
        record.duration_ms
        for record in records
        if record.duration_ms is not None
    ]
    costs = [
        cost
        for record in records
        if (
            cost := _estimate_request_cost(
                record,
                pricing_by_model.get(record.model_name),
            )
        )
        is not None
    ]
    request_count = len(records)
    unavailable_usage = sum(
        record.input_tokens is None
        and record.output_tokens is None
        and record.total_tokens is None
        for record in records
    )
    incomplete_usage = sum(
        any(
            value is None
            for value in (
                record.input_tokens,
                record.output_tokens,
                record.total_tokens,
            )
        )
        and not (
            record.input_tokens is None
            and record.output_tokens is None
            and record.total_tokens is None
        )
        for record in records
    )

    return LLMUsageAggregate(
        total_logical_requests=request_count,
        successful_requests=sum(record.success for record in records),
        failed_requests=sum(not record.success for record in records),
        success_rate=(
            sum(record.success for record in records) / request_count
            if request_count
            else None
        ),
        failure_rate=(
            sum(not record.success for record in records) / request_count
            if request_count
            else None
        ),
        input_tokens=_sum_known([record.input_tokens for record in records]),
        output_tokens=_sum_known([record.output_tokens for record in records]),
        total_tokens=_sum_known([record.total_tokens for record in records]),
        requests_with_input_tokens=sum(
            record.input_tokens is not None for record in records
        ),
        requests_with_output_tokens=sum(
            record.output_tokens is not None for record in records
        ),
        requests_with_total_tokens=sum(
            record.total_tokens is not None for record in records
        ),
        requests_with_unavailable_token_metadata=unavailable_usage,
        requests_with_incomplete_token_metadata=incomplete_usage,
        average_latency_ms=fmean(latencies) if latencies else None,
        requests_with_latency=len(latencies),
        average_attempts_per_request=(
            fmean([record.attempt_count for record in records])
            if records
            else None
        ),
        estimated_cost_usd=math.fsum(costs) if costs else None,
        requests_with_estimated_cost=len(costs),
        requests_without_estimated_cost=request_count - len(costs),
        by_model=[
            _group_metrics(key, by_model[key], pricing_by_model)
            for key in sorted(by_model)
        ],
        by_operation=[
            _group_metrics(key, by_operation[key], pricing_by_model)
            for key in sorted(by_operation)
        ],
    )
