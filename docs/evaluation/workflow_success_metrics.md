# AXIS — Phase 05.4: Workflow Success Metrics

## Purpose and architecture

`backend/app/evaluation/workflow_metrics.py` calculates deterministic aggregate
metrics from existing workflow execution records. It uses the actual
`WorkflowStatus` enum and projects only the status, retry/recovery counters,
failure stage, and duration timestamps needed for the calculations.

The evaluator does not query a database or call workflow, recovery, retry,
Gemini, or Qdrant services. It accepts a list of existing
`WorkflowExecution` objects, `WorkflowMetricsRecord` instances, or mappings
with the relevant fields. Other input fields are ignored, and aggregate results
do not include user IDs, original inputs, final responses, or error messages.

## Workflow state and denominator policies

- `COMPLETED` and `FAILED` are resolved outcomes. `PENDING`, `RUNNING`,
  `RETRYING`, and `INTERRUPTED` are unresolved. In particular,
  `INTERRUPTED` is not counted as failed because it can be recovered.
- **Workflow success rate** = completed / (completed + failed).
- **Workflow failure rate** = failed / (completed + failed).
- **Completion rate** = completed / all workflows, including unresolved ones.
- **Retry frequency** = workflows with `retry_count > 0` / all workflows.
- **Recovery frequency** = workflows with `recovery_attempts > 0` / all
  workflows.
- **Recovery success rate** = completed workflows with recovery attempts /
  resolved workflows with recovery attempts. A resolved recovery attempt is a
  workflow with at least one recovery attempt whose final status is
  `COMPLETED` or `FAILED`. Failed recovery workflows remain in the denominator;
  unresolved recovery workflows are excluded and reported separately.

Attempt frequencies count workflows, not attempt events: a workflow with
multiple retries still contributes one workflow to retry frequency. The
aggregate also reports total retry and recovery attempt counts.

All rates are fractions in `[0, 1]`, not percentages. If a rate's denominator
is zero, the rate is `None`. Empty input produces zero counts, empty failure
distribution, and undefined rates/durations.

## Duration metrics

Average and median duration are calculated for completed workflows only:

```text
duration_seconds = (completed_at - started_at).total_seconds()
```

Every completed record must contain both timestamps, and `completed_at` cannot
precede `started_at`. Naive datetimes are treated as UTC, matching the workflow
service's timestamp normalization convention; timezone-aware values are
converted to UTC before subtraction. Non-completed workflows may omit duration
timestamps and do not contribute duration values.

## Failure-stage distribution

The distribution includes only `FAILED` workflows and groups by `failed_node`.
Each entry reports `workflow_count` and its `share` of all failed workflows.
Missing or whitespace-only stage values are retained in a `failed_node: None`
bucket rather than silently removed. Entries are sorted by stage name, with
the missing-stage bucket last. The shares sum to 1 when there is at least one
failed workflow; the distribution is empty when there are none.

## Validation and result shape

`WorkflowMetricsRecord` validates status values, non-negative integer retry
and recovery counters, and completed-workflow timestamps. The aggregate
`WorkflowMetricsResult` is also a Pydantic model that checks outcome and
recovery count consistency and ensures the failure-stage distribution accounts
for every failed workflow.

No per-workflow identifiers or user content are copied to the result. Failure
stage labels are retained as operational aggregate dimensions.

## Example

```python
from app.evaluation import evaluate_workflow_metrics

report = evaluate_workflow_metrics(workflow_records)

print(report.workflow_success_rate)
print(report.average_completed_duration_seconds)
print(report.recovery_success_rate)
for stage in report.failure_stage_distribution:
    print(stage.failed_node, stage.workflow_count, stage.share)
```

## Limitations

These are descriptive aggregates over the supplied records, not a causal
assessment of workflow behavior. Results depend on the dataset's time window,
status freshness, and integrity of its retry/recovery counters and timestamps.
Unresolved workflows are excluded from resolved-outcome rates, so those rates
can look more favorable when many workflows remain unresolved; inspect
`unresolved_count` and `unresolved_recovery_workflows` alongside the rates.
Failure-stage distribution describes where failures were recorded and does not
identify root cause or measure user-visible impact.

## Running the tests

From `backend/`:

```powershell
.venv\Scripts\python.exe -m pytest app/evaluation/test_workflow_metrics.py -v
```
