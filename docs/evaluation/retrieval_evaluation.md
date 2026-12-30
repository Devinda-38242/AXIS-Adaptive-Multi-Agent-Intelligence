# AXIS — Phase 05.3: Retrieval Evaluation

## Purpose and architecture

This module provides a deterministic, offline evaluator for ranked retrieval
results labelled by a human-maintained test dataset. It lives in
`backend/app/evaluation/retrieval_evaluation.py` and uses Pydantic models for
input validation and inspectable per-query and aggregate results. It does not
call the live RAG retrieval service, Qdrant, Gemini, or an external provider.
The production retrieval pipeline and agent routing remain unchanged.

The evaluator accepts retrieved chunk identifiers in rank order, along with
manually assigned relevance grades. It measures those supplied results against
the supplied labels; it does not fetch or re-rank documents itself.

## Evaluation case structure

Each `RetrievalEvaluationCase` includes:

```python
{
    "query_id": "annual-revenue",
    "query": "What was the annual revenue?",
    "relevance_judgements": [
        {"chunk_id": "revenue-chunk-1", "relevance_grade": 3},
        {"chunk_id": "finance-chunk-4", "relevance_grade": 1},
        {"chunk_id": "unrelated-chunk", "relevance_grade": 0},
    ],
    "retrieved_chunk_ids": ["revenue-chunk-1", "finance-chunk-4"],
}
```

`query_id` must be unique within an aggregate evaluation. `query` must contain
non-whitespace text. `relevance_judgements` is required, but an explicitly
empty list is valid and means that the query has no labelled relevant chunks.
Omitting the field or passing `None` is invalid, so missing labels cannot be
mistaken for an intentional empty judgement set. Judged chunk identifiers must
be unique. `retrieved_chunk_ids` is an ordered list and may be empty, but its
identifiers must be non-empty and unique.

Relevance grades are non-negative integers: grade `0` means non-relevant, and
larger grades indicate stronger relevance. The maximum grade is not fixed by
the evaluator; keep the grade scale consistent across the labelled dataset.

## Metrics

The default cutoffs are `K = 1, 3, 5`. A caller may provide any non-empty list
or tuple of distinct positive integers.

- **Precision@K** = relevant retrieved chunks among the first `K` / `K`.
  The denominator remains `K` even when fewer than `K` chunks were retrieved.
  A retrieved chunk is relevant when its judgement grade is greater than zero;
  an unjudged retrieved chunk counts as non-relevant.
- **Recall@K** = relevant retrieved chunks among the first `K` / total
  ground-truth relevant chunks (judgement grade greater than zero).
- **MRR** = `1 / rank` of the first retrieved chunk with a positive relevance
  grade, or `0` if no relevant chunk was retrieved. It is averaged across all
  evaluated queries and is not cutoff-specific.
- **NDCG@K** uses graded relevance. Gain is `2^grade - 1`; the discount at
  one-based rank `r` is `log2(r + 1)`. DCG is the sum of gain divided by
  discount for the first `K` retrieved chunks. IDCG is the same sum for all
  judged grades sorted from highest to lowest, truncated to `K`. NDCG is
  `DCG / IDCG`. The implementation scales gains by the same positive constant
  for DCG and IDCG, which preserves this ratio and avoids numeric overflow for
  unusually large grades.

## Aggregation semantics

`evaluate_retrieval_cases` reports an unweighted macro mean: each query with a
defined value contributes one equally weighted value. Results retain all
`RetrievalQueryResult` entries, including the original query, judgements,
retrieved identifiers, and per-query metrics.

For every aggregate metric, `queries_included` and `queries_excluded` show the
number of query values used or omitted. Precision@K and MRR are defined for
every valid query. For a query with zero relevant chunks, Recall@K and NDCG@K
are undefined (`None`) and excluded from their respective means. If no query
has a defined value for an aggregate metric, that aggregate value is `None`.
Aggregates require at least one evaluation case.

## Example

```python
from app.evaluation import evaluate_retrieval_cases

report = evaluate_retrieval_cases(
    [
        {
            "query_id": "annual-revenue",
            "query": "What was the annual revenue?",
            "relevance_judgements": [
                {"chunk_id": "revenue-chunk-1", "relevance_grade": 3},
                {"chunk_id": "finance-chunk-4", "relevance_grade": 1},
            ],
            "retrieved_chunk_ids": ["revenue-chunk-1", "finance-chunk-4"],
        }
    ],
    k_values=(1, 3, 5),
)

for metric in report.metrics:
    print(metric.metric, metric.k, metric.value, metric.queries_excluded)
```

For a single query without aggregate reporting, use
`evaluate_retrieval_case(case, k_values=(1, 3, 5))`.

## Validation and edge-case policies

- Empty or whitespace-only queries, missing ground-truth judgements, invalid
  types, negative or non-integer grades, blank identifiers, and duplicate
  judged/retrieved identifiers are rejected with Pydantic validation errors.
- Repeated query IDs in a batch, empty batches, and empty, duplicate, or
  non-positive `K` values are rejected.
- Fewer than `K` retrieved chunks do not cause padding; Precision@K still
  divides by `K`, and DCG uses only the available retrieved chunks.
- A query with zero relevant judgements has normal Precision@K, Recall@K
  `None`, MRR `0.0`, and NDCG@K `None`.
- An unjudged retrieved chunk is treated as non-relevant. Label the test set
  consistently to avoid treating incomplete annotation as a definitive
  negative.

## Limitations

This framework evaluates a labelled test dataset and **does not independently
prove the effectiveness of all live AXIS RAG retrieval operations**. The caller
supplies result IDs; this code does not execute queries against Qdrant, verify
that IDs correspond to current production chunks, assess answer faithfulness,
or measure end-to-end agent behavior. Scores depend on the coverage and
consistency of human relevance judgements and the representativeness of the
chosen queries.

## Running the tests

From `backend/`:

```powershell
.venv\Scripts\python.exe -m pytest app/evaluation/test_retrieval_evaluation.py -v
```
