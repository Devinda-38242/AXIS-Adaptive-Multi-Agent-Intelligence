"""Deterministic offline tests for retrieval-quality metrics."""

import math

import pytest
from pydantic import ValidationError

from app.evaluation.retrieval_evaluation import (
    RetrievalEvaluationCase,
    RetrievalMetricName,
    evaluate_retrieval_case,
    evaluate_retrieval_cases,
)


def _case(
    query_id: str,
    judgements: list[tuple[str, int]],
    retrieved: list[str],
    *,
    query: str = "find relevant material",
) -> dict:
    return {
        "query_id": query_id,
        "query": query,
        "relevance_judgements": [
            {"chunk_id": chunk_id, "relevance_grade": grade}
            for chunk_id, grade in judgements
        ],
        "retrieved_chunk_ids": retrieved,
    }


def _value(result, metric: RetrievalMetricName, k: int | None = None):
    return next(
        item.value
        for item in result.metrics
        if item.metric == metric and item.k == k
    )


def _aggregate_metric(result, metric: RetrievalMetricName, k: int | None = None):
    return next(
        item
        for item in result.metrics
        if item.metric == metric and item.k == k
    )


def test_perfect_retrieval_with_multiple_cutoffs():
    result = evaluate_retrieval_case(
        _case("q1", [("a", 3), ("b", 1)], ["a", "b"]),
        k_values=(1, 3, 5),
    )

    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 1) == 1.0
    assert _value(result, RetrievalMetricName.RECALL_AT_K, 1) == 0.5
    assert _value(result, RetrievalMetricName.NDCG_AT_K, 1) == 1.0
    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 3) == pytest.approx(2 / 3)
    assert _value(result, RetrievalMetricName.RECALL_AT_K, 3) == 1.0
    assert _value(result, RetrievalMetricName.NDCG_AT_K, 3) == 1.0
    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 5) == pytest.approx(2 / 5)
    assert _value(result, RetrievalMetricName.MRR) == 1.0


def test_completely_irrelevant_retrieval_has_zero_scores():
    result = evaluate_retrieval_case(
        _case("q1", [("gold", 2)], ["wrong-1", "wrong-2"]),
        k_values=(3,),
    )

    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 3) == 0.0
    assert _value(result, RetrievalMetricName.RECALL_AT_K, 3) == 0.0
    assert _value(result, RetrievalMetricName.NDCG_AT_K, 3) == 0.0
    assert _value(result, RetrievalMetricName.MRR) == 0.0


def test_partially_relevant_results_count_only_relevant_chunks():
    result = evaluate_retrieval_case(
        _case("q1", [("a", 3), ("b", 0), ("c", 1)], ["b", "a", "c"]),
        k_values=(3,),
    )

    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 3) == pytest.approx(2 / 3)
    assert _value(result, RetrievalMetricName.RECALL_AT_K, 3) == 1.0
    assert _value(result, RetrievalMetricName.MRR) == 0.5


def test_ndcg_rewards_correct_graded_ranking():
    judgements = [("high", 3), ("low", 1)]
    correctly_ranked = evaluate_retrieval_case(
        _case("q1", judgements, ["high", "low"]),
        k_values=(2,),
    )
    incorrectly_ranked = evaluate_retrieval_case(
        _case("q2", judgements, ["low", "high"]),
        k_values=(2,),
    )

    expected_swapped = (
        1 / math.log2(2) + 7 / math.log2(3)
    ) / (
        7 / math.log2(2) + 1 / math.log2(3)
    )
    assert _value(correctly_ranked, RetrievalMetricName.NDCG_AT_K, 2) == 1.0
    assert _value(
        incorrectly_ranked,
        RetrievalMetricName.NDCG_AT_K,
        2,
    ) == pytest.approx(expected_swapped)
    assert _value(incorrectly_ranked, RetrievalMetricName.NDCG_AT_K, 2) < 1.0
    assert _value(correctly_ranked, RetrievalMetricName.MRR) == 1.0
    assert _value(incorrectly_ranked, RetrievalMetricName.MRR) == 1.0


def test_empty_retrieval_uses_requested_k_as_precision_denominator():
    result = evaluate_retrieval_case(
        _case("q1", [("a", 1)], []),
        k_values=(1, 3),
    )

    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 1) == 0.0
    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 3) == 0.0
    assert _value(result, RetrievalMetricName.RECALL_AT_K, 3) == 0.0
    assert _value(result, RetrievalMetricName.NDCG_AT_K, 3) == 0.0
    assert _value(result, RetrievalMetricName.MRR) == 0.0


@pytest.mark.parametrize(
    "judgements",
    [[], [("judged-nonrelevant", 0)]],
)
def test_zero_relevant_query_has_defined_precision_and_mrr_only(judgements):
    result = evaluate_retrieval_case(
        _case("q1", judgements, ["unjudged"]),
        k_values=(1,),
    )

    assert _value(result, RetrievalMetricName.PRECISION_AT_K, 1) == 0.0
    assert _value(result, RetrievalMetricName.RECALL_AT_K, 1) is None
    assert _value(result, RetrievalMetricName.NDCG_AT_K, 1) is None
    assert _value(result, RetrievalMetricName.MRR) == 0.0


def test_aggregate_macro_metrics_exclude_only_undefined_query_values():
    result = evaluate_retrieval_cases(
        [
            _case("relevant", [("a", 2)], ["a"]),
            _case("no-relevant", [], ["unjudged"]),
        ],
        k_values=(1,),
    )

    assert result.query_count == 2
    assert len(result.query_results) == 2
    precision = _aggregate_metric(result, RetrievalMetricName.PRECISION_AT_K, 1)
    recall = _aggregate_metric(result, RetrievalMetricName.RECALL_AT_K, 1)
    ndcg = _aggregate_metric(result, RetrievalMetricName.NDCG_AT_K, 1)
    mrr = _aggregate_metric(result, RetrievalMetricName.MRR)
    assert precision.value == 0.5
    assert precision.queries_included == 2
    assert precision.queries_excluded == 0
    assert recall.value == 1.0
    assert recall.queries_included == 1
    assert recall.queries_excluded == 1
    assert ndcg.value == 1.0
    assert ndcg.queries_excluded == 1
    assert mrr.value == 0.5
    assert mrr.queries_excluded == 0


def test_aggregate_metric_is_none_when_all_query_values_are_undefined():
    result = evaluate_retrieval_cases(
        [_case("no-relevant", [], ["unjudged"])],
        k_values=(1,),
    )

    recall = _aggregate_metric(result, RetrievalMetricName.RECALL_AT_K, 1)
    ndcg = _aggregate_metric(result, RetrievalMetricName.NDCG_AT_K, 1)
    assert recall.value is None
    assert recall.queries_included == 0
    assert recall.queries_excluded == 1
    assert ndcg.value is None
    assert ndcg.queries_included == 0
    assert ndcg.queries_excluded == 1


def test_aggregate_averages_different_query_ranks():
    result = evaluate_retrieval_cases(
        [
            _case("first", [("a", 1)], ["a"]),
            _case("second", [("b", 1)], ["wrong", "b"]),
        ],
        k_values=(1, 3),
    )

    assert _aggregate_metric(result, RetrievalMetricName.MRR).value == 0.75
    assert _aggregate_metric(
        result,
        RetrievalMetricName.RECALL_AT_K,
        1,
    ).value == 0.5
    assert result.k_values == [1, 3]


def test_empty_or_missing_ground_truth_is_rejected_only_when_missing():
    valid_empty = RetrievalEvaluationCase.model_validate(
        _case("q1", [], [])
    )
    assert valid_empty.relevance_judgements == []

    missing = _case("q2", [], [])
    del missing["relevance_judgements"]
    with pytest.raises(ValidationError, match="relevance_judgements"):
        RetrievalEvaluationCase.model_validate(missing)
    with pytest.raises(ValidationError):
        RetrievalEvaluationCase.model_validate(
            {**_case("q3", [], []), "relevance_judgements": None}
        )


@pytest.mark.parametrize(
    "case",
    [
        _case("q", [("a", 1)], [], query="   "),
        _case("q", [("a", 1)], ["a", "a"]),
        _case("q", [("a", 1), ("a", 2)], []),
        _case("q", [("a", -1)], []),
        _case("q", [("a", True)], []),
        _case("q", [("a", 1.5)], []),
        _case("q", [("a", 1)], [1]),
    ],
)
def test_malformed_cases_are_rejected(case):
    with pytest.raises(ValidationError):
        RetrievalEvaluationCase.model_validate(case)


def test_invalid_case_types_and_empty_batch_are_rejected():
    with pytest.raises(ValidationError):
        evaluate_retrieval_case("not a case")
    with pytest.raises(TypeError, match="list"):
        evaluate_retrieval_cases(())
    with pytest.raises(ValueError, match="At least one"):
        evaluate_retrieval_cases([])


@pytest.mark.parametrize(
    "k_values",
    [(), [], (0,), (-1,), (1, 1), (True,), (1.5,), "3"],
)
def test_invalid_k_values_are_rejected(k_values):
    with pytest.raises((TypeError, ValueError)):
        evaluate_retrieval_case(_case("q", [("a", 1)], ["a"]), k_values=k_values)


def test_duplicate_query_ids_are_rejected_in_aggregate():
    case = _case("same", [("a", 1)], ["a"])
    with pytest.raises(ValueError, match="identifiers must be unique"):
        evaluate_retrieval_cases([case, case], k_values=(1,))

