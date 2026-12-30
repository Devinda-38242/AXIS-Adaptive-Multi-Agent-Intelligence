"""Deterministic tests for LLM usage aggregation and cost estimates."""

import math

import pytest
from pydantic import ValidationError

from app.evaluation.cost_monitoring import (
    LLMUsageAggregate,
    ModelPricing,
    aggregate_llm_usage,
)


def _event(
    *,
    model: str = "gemini-text",
    operation: str = "generate_text",
    success: bool = True,
    attempts: int = 1,
    duration: float | None = 100.0,
    input_tokens: int | None = 100,
    output_tokens: int | None = 20,
    total_tokens: int | None = 120,
) -> dict:
    return {
        "model_name": model,
        "operation_type": operation,
        "success": success,
        "attempt_count": attempts,
        "duration_ms": duration,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def test_empty_llm_dataset_has_no_rates_measurements_or_estimates():
    result = aggregate_llm_usage([])

    assert result.total_logical_requests == 0
    assert result.success_rate is None
    assert result.failure_rate is None
    assert result.input_tokens is None
    assert result.average_latency_ms is None
    assert result.average_attempts_per_request is None
    assert result.estimated_cost_usd is None
    assert result.by_model == []
    assert result.by_operation == []


def test_aggregates_requests_tokens_latency_attempts_and_missing_metadata():
    events = [
        _event(attempts=2),
        _event(
            success=False,
            attempts=1,
            duration=300.0,
            input_tokens=50,
            output_tokens=None,
            total_tokens=None,
        ),
        _event(
            model="gemini-embedding",
            operation="embed_texts",
            duration=50.0,
            input_tokens=100,
            output_tokens=None,
            total_tokens=100,
        ),
        _event(
            duration=None,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
        ),
    ]
    result = aggregate_llm_usage(events)

    assert result.total_logical_requests == 4
    assert result.successful_requests == 3
    assert result.failed_requests == 1
    assert result.success_rate == 0.75
    assert result.failure_rate == 0.25
    assert result.input_tokens == 250
    assert result.output_tokens == 20
    assert result.total_tokens == 220
    assert result.requests_with_input_tokens == 3
    assert result.requests_with_output_tokens == 1
    assert result.requests_with_total_tokens == 2
    assert result.requests_with_unavailable_token_metadata == 1
    assert result.requests_with_incomplete_token_metadata == 2
    assert result.average_latency_ms == 150.0
    assert result.requests_with_latency == 3
    assert result.average_attempts_per_request == 1.25
    assert [item.group for item in result.by_model] == [
        "gemini-embedding",
        "gemini-text",
    ]
    assert [item.group for item in result.by_operation] == [
        "embed_texts",
        "generate_text",
    ]


def test_cost_estimates_use_only_explicit_text_and_embedding_rates():
    result = aggregate_llm_usage(
        [
            _event(),
            _event(
                success=False,
                input_tokens=50,
                output_tokens=None,
                total_tokens=None,
            ),
            _event(
                model="gemini-embedding",
                operation="embed_texts",
                input_tokens=100,
                output_tokens=None,
                total_tokens=100,
            ),
        ],
        pricing=[
            ModelPricing(
                model_name="gemini-text",
                input_usd_per_million_tokens=2.0,
                output_usd_per_million_tokens=4.0,
            ),
            ModelPricing(
                model_name="gemini-embedding",
                embedding_usd_per_million_tokens=1.0,
            ),
        ],
    )

    assert result.estimated_cost_usd == pytest.approx(0.00038)
    assert result.requests_with_estimated_cost == 2
    assert result.requests_without_estimated_cost == 1
    text = next(item for item in result.by_model if item.group == "gemini-text")
    embed = next(
        item for item in result.by_operation if item.group == "embed_texts"
    )
    assert text.estimated_cost_usd == pytest.approx(0.00028)
    assert text.requests_with_estimated_cost == 1
    assert text.requests_with_latency == 2
    assert embed.estimated_cost_usd == pytest.approx(0.0001)


def test_cost_is_none_when_usage_or_required_pricing_is_missing():
    missing_usage = aggregate_llm_usage(
        [_event(input_tokens=None, output_tokens=None, total_tokens=None)],
        pricing=[
            ModelPricing(
                model_name="gemini-text",
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=1.0,
            )
        ],
    )
    missing_pricing = aggregate_llm_usage([_event()])
    partial_pricing = aggregate_llm_usage(
        [_event()],
        pricing=[
            ModelPricing(
                model_name="gemini-text",
                input_usd_per_million_tokens=1.0,
            )
        ],
    )

    assert missing_usage.estimated_cost_usd is None
    assert missing_usage.requests_with_estimated_cost == 0
    assert missing_pricing.estimated_cost_usd is None
    assert partial_pricing.estimated_cost_usd is None


@pytest.mark.parametrize(
    "pricing",
    [
        {"model_name": "m", "input_usd_per_million_tokens": -1},
        {"model_name": "m", "input_usd_per_million_tokens": math.inf},
        {"model_name": "m", "input_usd_per_million_tokens": math.nan},
        {"model_name": "m"},
    ],
)
def test_invalid_pricing_is_rejected(pricing):
    with pytest.raises(ValidationError):
        ModelPricing.model_validate(pricing)


def test_duplicate_pricing_models_and_invalid_usage_are_rejected():
    price = ModelPricing(
        model_name="gemini-text",
        input_usd_per_million_tokens=1.0,
    )
    with pytest.raises(ValueError, match="unique"):
        aggregate_llm_usage([], pricing=[price, price])

    with pytest.raises(ValidationError):
        aggregate_llm_usage([_event(attempts=0)])
    with pytest.raises(ValidationError):
        aggregate_llm_usage([_event(duration=-1)])
    with pytest.raises(ValidationError):
        aggregate_llm_usage([_event(input_tokens=-1)])


def test_aggregate_result_rejects_inconsistent_request_counts():
    valid = aggregate_llm_usage([_event()])
    invalid = {
        **valid.model_dump(),
        "successful_requests": 0,
    }

    with pytest.raises(ValidationError, match="counts"):
        LLMUsageAggregate.model_validate(invalid)

