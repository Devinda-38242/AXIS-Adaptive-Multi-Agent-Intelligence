# AXIS Tool-Selection Evaluation

Phase 05.2 adds deterministic evaluation of the Python functions AXIS
actually invokes. It evaluates AXIS's **current explicit Python tool
invocation logic**. It does not claim to evaluate autonomous Gemini function
calling.

## Architecture

AXIS has two distinct levels of routing:

1. The orchestrator asks Gemini for an execution plan containing workflow
   nodes. LangGraph routes between those nodes, such as `analytics`,
   `prediction`, and `research`.
2. Python code in an agent or node invokes ordinary Python functions. For
   example, the Analytics Agent calls descriptive statistics, correlation,
   and distribution functions, then conditionally calls group analysis.

Gemini is not bound to these Python functions as callable tools. Tool
selection in this architecture means evaluating the explicit Python
conditional and sequence that chooses which function call sites run.

The evaluation implementation is additive:

- `app.evaluation.tool_selection` defines call events, expected calls,
  evaluation cases, case results, aggregate metrics, and evaluation
  functions.
- `app.evaluation.__init__` re-exports those APIs without changing the
  Phase 05.1 evaluator registry or its agent scoring.
- Tests call the real agents or workflow nodes and patch functions at the
  names imported by those call sites. Test wrappers record each invocation
  and its outcome. No production observer, workflow change, or live external
  service is required.

## Data structures

### `ToolCallEvent`

An observed invocation contains:

- `tool_name`: a stable, module-qualified function identity, for example
  `app.agentic.tools.analytics_tools.group_analysis`.
- `attempted`: whether the invocation was attempted. Non-attempted events are
  excluded from selection counts.
- `execution_status`: `succeeded`, `failed`, or `unknown`.
- Optional `attempt_id` for distinguishing retries or repeated invocations.
- Optional bounded, flat diagnostic `metadata`.

Events do not contain arguments or return values. Metadata is limited to
primitive values and rejects sensitive or payload-like key names; callers
should still avoid storing identifying or sensitive values.

A failed event with `attempted=True` counts as a selected tool. It contributes
to execution failure metrics, not to false selections.

### `ExpectedToolCall` and `ToolSelectionCase`

An expected call names one required tool and may list acceptable
`alternatives`. Its `disposition` is one of:

- `required`: included in matching and false-negative counts.
- `skipped`: explicitly not expected for the case.
- `inapplicable`: not relevant to the case.

Skipped and inapplicable calls do not create false negatives. If one is
actually attempted and is not otherwise required, it is an unexpected call.

A `ToolSelectionCase` contains a unique case identifier, description,
expected and observed call sequences, a flag controlling order sensitivity,
and optional bounded metadata describing the configuration. Repeated entries
are meaningful: two expected calls to the same function require two observed
attempts.

### Case and aggregate results

`ToolSelectionEvaluationResult` includes the original expectations and
observations, one-to-one matched calls, missing and unexpected calls,
selection metrics, execution outcomes, and deterministic `CheckResult`
diagnostics.

`ToolSelectionAggregateResult` contains every case result plus micro and
macro summaries. It does not use `AgentEvaluationResult.overall_score`;
tool selection and execution success remain separate from Phase 05.1 agent
quality scores.

## Matching and metrics

Matching is one-to-one and multiset-aware. Each required expected call can
match at most one attempted observed call whose identity is the expected
name or one of its alternatives. A maximum matching is used, so an observed
duplicate cannot satisfy multiple expectations and alternative overlaps do
not cause greedy matching errors.

When `order_sensitive=True`, an order-preserving match is also calculated.
Order is reported independently from selection counts: a correctly selected
multiset in the wrong order can have perfect precision and recall but fail
the order check and exact match. When order sensitivity is disabled, order
does not affect exact match.

For each case:

- `TP`: matched expected/observed call pairs.
- `FP`: attempted observed calls left unmatched.
- `FN`: required expected calls left unmatched.
- `precision = TP / (TP + FP)`.
- `recall = TP / (TP + FN)`.
- `F1 = 2 * precision * recall / (precision + recall)`.
- `exact_match`: no false positives or false negatives, and—when enabled—
  matched calls preserve expected order.

Zero-denominator behavior is explicit:

- Precision and recall are `0.0` when their denominator is zero.
- F1 is `0.0` when precision plus recall is zero.
- An empty expected and observed sequence is an exact match, although its
  precision, recall, and F1 are all `0.0`.
- For an aggregate with no cases, micro precision/recall/F1 are `0.0`;
  macro rates and exact-match rate are `None` because there are no cases to
  average.

Execution success is computed separately over attempted calls with known
outcomes: `successes / (successes + failures)`. Unknown outcomes do not enter
that denominator. The rate is `None` when no attempted call has a known
outcome.

### Aggregation

- **Micro** precision, recall, and F1 pool TP, FP, and FN across cases before
  calculating rates. Execution success pools known successes and failures.
- **Macro** precision, recall, and F1 are unweighted means of the per-case
  rates. Exact-match rate and order accuracy are also means of their
  per-case booleans. Macro execution success averages only case rates with
  known execution outcomes.

Cases with empty call lists remain cases in macro selection and exact-match
averages; their per-case selection rates follow the zero-denominator rules
above. Order accuracy averages cases marked order-sensitive only.

## Covered AXIS invocation paths

Tests observe calls through the current production call paths for:

- Data Understanding profile generation.
- Data Processing inspect → clean → inspect sequence.
- Analytics' three fixed analysis calls and conditional group analysis.
- Prediction regression/classification dispatch and the new-data prediction
  function.
- Visualization dispatch for all supported chart types.
- Research source search.
- Dataset ingestion, including its already-loaded skip path.
- RAG retrieval, including its disabled skip path.

Agent and node functions are exercised directly. Gemini is replaced with an
async mock; research providers, document storage, and vector retrieval are
mocked at their call boundaries. The test observer records events in the
wrappers installed at the importing call sites, including failed calls.

## Running tests

From `backend`:

```powershell
.\.venv\Scripts\python.exe -m pytest app\evaluation\test_tool_selection.py -q
```

Run the complete backend application suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest app -q
```

The tool-selection suite makes no live Gemini, research-provider, PostgreSQL,
or Qdrant calls.

## Limitations

- Production workflow state records node execution and selected result data,
  not a durable event for every internal Python function invocation. The
  call-site observer in this phase's tests proves the covered paths; it is
  not a production telemetry system.
- Expected calls are deterministic evaluation labels supplied by the
  evaluation case. They should describe the task/configuration being tested,
  not be inferred from the observed output.
- Tool identity matching is exact apart from explicitly configured
  alternatives. Renames should update evaluation cases.
- Execution outcome `unknown` is useful when only selection was observed;
  it does not imply success.
- The framework does not evaluate Gemini tool calling, tool argument
  quality, downstream result quality, or workflow node routing. Those remain
  separate concerns.
