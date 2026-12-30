"""Deterministic evaluation of ranked document-chunk retrieval results."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RetrievalMetricName(str, Enum):
    """Names of metrics reported by the retrieval evaluator."""

    PRECISION_AT_K = "precision_at_k"
    RECALL_AT_K = "recall_at_k"
    MRR = "mrr"
    NDCG_AT_K = "ndcg_at_k"


class RelevanceJudgement(BaseModel):
    """Manually labelled relevance grade for one document chunk."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: str = Field(min_length=1)
    relevance_grade: int = Field(ge=0, strict=True)

    @field_validator("chunk_id")
    @classmethod
    def validate_chunk_id(cls, chunk_id: str) -> str:
        if not chunk_id.strip() or chunk_id != chunk_id.strip():
            raise ValueError("Chunk identifiers must be non-empty and trimmed.")
        return chunk_id


class RetrievalEvaluationCase(BaseModel):
    """Ground-truth labels and ranked result identifiers for one query."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    relevance_judgements: list[RelevanceJudgement]
    retrieved_chunk_ids: list[str]

    @field_validator("query_id")
    @classmethod
    def validate_query_id(cls, query_id: str) -> str:
        if not query_id.strip() or query_id != query_id.strip():
            raise ValueError("Query identifiers must be non-empty and trimmed.")
        return query_id

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        if not query.strip():
            raise ValueError("Query text must not be empty.")
        return query

    @field_validator("retrieved_chunk_ids")
    @classmethod
    def validate_retrieved_chunk_ids(
        cls,
        chunk_ids: list[str],
    ) -> list[str]:
        for chunk_id in chunk_ids:
            if not chunk_id.strip() or chunk_id != chunk_id.strip():
                raise ValueError(
                    "Retrieved chunk identifiers must be non-empty and trimmed."
                )
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Retrieved chunk identifiers must be unique.")
        return chunk_ids

    @model_validator(mode="after")
    def validate_unique_judgements(self) -> RetrievalEvaluationCase:
        judged_ids = [
            judgement.chunk_id for judgement in self.relevance_judgements
        ]
        if len(judged_ids) != len(set(judged_ids)):
            raise ValueError("Relevance judgement chunk identifiers must be unique.")
        return self


class RetrievalMetricResult(BaseModel):
    """One metric value for a single query; undefined values are ``None``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    metric: RetrievalMetricName
    k: int | None
    value: float | None


class RetrievalQueryResult(BaseModel):
    """Metrics and input data retained for inspection for one query."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: str
    query: str
    relevance_judgements: list[RelevanceJudgement]
    retrieved_chunk_ids: list[str]
    relevant_chunk_count: int = Field(ge=0)
    metrics: list[RetrievalMetricResult]


class RetrievalAggregateMetric(BaseModel):
    """Macro-averaged metric and its defined/excluded query counts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    metric: RetrievalMetricName
    k: int | None
    value: float | None
    queries_included: int = Field(ge=0)
    queries_excluded: int = Field(ge=0)


class RetrievalAggregateResult(BaseModel):
    """Per-query outcomes and transparent macro averages across queries."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query_count: int = Field(ge=1)
    k_values: list[int]
    query_results: list[RetrievalQueryResult]
    metrics: list[RetrievalAggregateMetric]


def _validate_k_values(k_values: list[int] | tuple[int, ...]) -> list[int]:
    if not isinstance(k_values, (list, tuple)):
        raise TypeError("K values must be provided as a list or tuple of integers.")
    if not k_values:
        raise ValueError("At least one K value is required.")
    if any(type(k) is not int or k <= 0 for k in k_values):
        raise ValueError("Every K value must be a positive integer.")
    if len(k_values) != len(set(k_values)):
        raise ValueError("K values must be unique.")
    return list(k_values)


def _discounted_gain(grade: int, maximum_grade: int, rank: int) -> float:
    """Return a commonly scaled gain divided by the log2(rank + 1) discount."""

    # Scaling all gains by 2**maximum_grade leaves NDCG unchanged and avoids
    # overflowing when an input grade is unusually large.
    gain = (2.0 ** (grade - maximum_grade)) - (2.0 ** -maximum_grade)
    return gain / math.log2(rank + 1)


def _metric_value(
    metric: RetrievalMetricName,
    k: int | None,
    *,
    retrieved_chunk_ids: list[str],
    grades: dict[str, int],
    relevant_chunk_count: int,
    first_relevant_rank: int | None,
) -> float | None:
    if metric == RetrievalMetricName.MRR:
        return 1.0 / first_relevant_rank if first_relevant_rank else 0.0

    if metric == RetrievalMetricName.PRECISION_AT_K:
        assert k is not None
        relevant_retrieved = sum(
            grades.get(chunk_id, 0) > 0
            for chunk_id in retrieved_chunk_ids[:k]
        )
        return relevant_retrieved / k

    if metric == RetrievalMetricName.RECALL_AT_K:
        if relevant_chunk_count == 0:
            return None
        assert k is not None
        relevant_retrieved = sum(
            grades.get(chunk_id, 0) > 0
            for chunk_id in retrieved_chunk_ids[:k]
        )
        return relevant_retrieved / relevant_chunk_count

    if relevant_chunk_count == 0:
        return None

    assert k is not None
    maximum_grade = max(grades.values())
    dcg = math.fsum(
        _discounted_gain(grades.get(chunk_id, 0), maximum_grade, rank)
        for rank, chunk_id in enumerate(retrieved_chunk_ids[:k], start=1)
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = math.fsum(
        _discounted_gain(grade, maximum_grade, rank)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / idcg


def evaluate_retrieval_case(
    case: RetrievalEvaluationCase | dict[str, Any],
    *,
    k_values: list[int] | tuple[int, ...] = (1, 3, 5),
) -> RetrievalQueryResult:
    """Evaluate one labelled query at the requested cutoffs."""

    validated_case = RetrievalEvaluationCase.model_validate(case)
    validated_k_values = _validate_k_values(k_values)
    grades = {
        judgement.chunk_id: judgement.relevance_grade
        for judgement in validated_case.relevance_judgements
    }
    relevant_chunk_count = sum(grade > 0 for grade in grades.values())
    first_relevant_rank = next(
        (
            rank
            for rank, chunk_id in enumerate(
                validated_case.retrieved_chunk_ids,
                start=1,
            )
            if grades.get(chunk_id, 0) > 0
        ),
        None,
    )

    metrics = [
        RetrievalMetricResult(
            metric=metric,
            k=k,
            value=_metric_value(
                metric,
                k,
                retrieved_chunk_ids=validated_case.retrieved_chunk_ids,
                grades=grades,
                relevant_chunk_count=relevant_chunk_count,
                first_relevant_rank=first_relevant_rank,
            ),
        )
        for k in validated_k_values
        for metric in (
            RetrievalMetricName.PRECISION_AT_K,
            RetrievalMetricName.RECALL_AT_K,
            RetrievalMetricName.NDCG_AT_K,
        )
    ]
    metrics.append(
        RetrievalMetricResult(
            metric=RetrievalMetricName.MRR,
            k=None,
            value=_metric_value(
                RetrievalMetricName.MRR,
                None,
                retrieved_chunk_ids=validated_case.retrieved_chunk_ids,
                grades=grades,
                relevant_chunk_count=relevant_chunk_count,
                first_relevant_rank=first_relevant_rank,
            ),
        )
    )

    return RetrievalQueryResult(
        query_id=validated_case.query_id,
        query=validated_case.query,
        relevance_judgements=validated_case.relevance_judgements,
        retrieved_chunk_ids=validated_case.retrieved_chunk_ids,
        relevant_chunk_count=relevant_chunk_count,
        metrics=metrics,
    )


def evaluate_retrieval_cases(
    cases: list[RetrievalEvaluationCase | dict[str, Any]],
    *,
    k_values: list[int] | tuple[int, ...] = (1, 3, 5),
) -> RetrievalAggregateResult:
    """Evaluate multiple labelled queries and return unweighted macro means."""

    if not isinstance(cases, list):
        raise TypeError("Evaluation cases must be provided as a list.")
    if not cases:
        raise ValueError("At least one retrieval evaluation case is required.")

    validated_k_values = _validate_k_values(k_values)
    query_results = [
        evaluate_retrieval_case(case, k_values=validated_k_values)
        for case in cases
    ]
    query_ids = [result.query_id for result in query_results]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Retrieval query identifiers must be unique.")

    metric_keys = [
        (metric, k)
        for k in validated_k_values
        for metric in (
            RetrievalMetricName.PRECISION_AT_K,
            RetrievalMetricName.RECALL_AT_K,
            RetrievalMetricName.NDCG_AT_K,
        )
    ] + [(RetrievalMetricName.MRR, None)]
    aggregate_metrics: list[RetrievalAggregateMetric] = []
    for metric, k in metric_keys:
        values = [
            result_metric.value
            for query_result in query_results
            for result_metric in query_result.metrics
            if result_metric.metric == metric and result_metric.k == k
        ]
        defined_values = [value for value in values if value is not None]
        aggregate_metrics.append(
            RetrievalAggregateMetric(
                metric=metric,
                k=k,
                value=(
                    math.fsum(defined_values) / len(defined_values)
                    if defined_values
                    else None
                ),
                queries_included=len(defined_values),
                queries_excluded=len(query_results) - len(defined_values),
            )
        )

    return RetrievalAggregateResult(
        query_count=len(query_results),
        k_values=validated_k_values,
        query_results=query_results,
        metrics=aggregate_metrics,
    )
