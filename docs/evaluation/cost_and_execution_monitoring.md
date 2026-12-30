# AXIS — Phase 05.5: Cost & Execution Monitoring

## Architecture

Monitoring is isolated from agent behavior and workflow state:

1. `GeminiService` captures one logical request event around each existing
   Gemini operation. The event tracks individual API attempts but does not
   store prompts, responses, keys, or request payloads.
2. `instrument_node` wraps the nodes registered in `app/agentic/graph.py`.
   LangGraph still owns routing, retry policy and checkpointing; every actual
   node invocation (including a retry invocation) gets its own timing event.
3. `LLMUsageEvent` and `WorkflowNodeExecutionEvent` store events in separate
   PostgreSQL tables. Persistence uses a fresh SQLAlchemy session in
   `asyncio.to_thread`, so synchronous database work does not block the event
   loop. There are no foreign keys to workflow rows because standalone graph
   and Gemini calls may have no corresponding workflow record.
4. `app/evaluation/cost_monitoring.py` and
   `app/evaluation/execution_monitoring.py` provide deterministic Pydantic
   input/output models and pure aggregation functions.

The new reversible Alembic revision is
`a4b9d1c7e325_add_monitoring_event_tables.py`, following revision
`f7a2c91e4b30`. Apply it before relying on persistent events:

```powershell
alembic upgrade head
```

## Gemini usage collection

`generate_text`, `generate_structured_json`, and `embed_texts` are instrumented
centrally by `GeminiService`. Each event has a unique event ID and logical
request ID, model, operation, start/end timestamps, monotonic elapsed
milliseconds, attempt count, success flag and error class name. A retrying text
request remains one logical event with multiple attempts. Embedding retry
behavior is unchanged (the existing operation makes one attempt).

Token fields come only from the response's Gemini `usage_metadata`:

- `prompt_token_count` → input tokens
- `candidates_token_count` → output tokens
- `total_token_count` → total tokens
- `cached_content_token_count`, `thoughts_token_count`, and
  `tool_use_prompt_token_count` are included when the SDK response provides
  valid values.

Missing or invalid provider values remain `None`. AXIS does not derive token
counts from text length. Provider metadata can differ by operation/model and
may omit fields; embedding usage in particular may provide only input usage.
Provider-reported usage is not a statement of billed usage.

## Cost estimates

`ModelPricing` accepts explicit, finite, non-negative USD rates per one million
tokens. No Gemini rate is built into AXIS. Pass pricing to
`aggregate_llm_usage(events, pricing=[...])`:

```python
from app.evaluation import ModelPricing, aggregate_llm_usage

report = aggregate_llm_usage(
    usage_events,
    pricing=[
        ModelPricing(
            model_name="your-configured-text-model",
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=3.0,
        ),
        ModelPricing(
            model_name="your-configured-embedding-model",
            embedding_usd_per_million_tokens=0.2,
        ),
    ],
)
print(report.estimated_cost_usd)  # estimated USD amount or None
```

For text generation, the estimate is:

```text
(reported_input_tokens * input_rate
 + reported_output_tokens * output_rate) / 1,000,000
```

For `embed_texts`, the estimate is:

```text
reported_input_tokens * embedding_rate / 1,000,000
```

Text estimates require both token counts and both rates; embedding estimates
require input tokens and the separate embedding rate. Missing usage/pricing
produces no estimate for that request. Aggregate totals sum only requests
whose costs could be estimated and expose the count covered. Every cost field
is explicitly named `estimated_cost_usd`; it is never an actual invoice or
billed-cost figure.

## Node timing

The graph wraps all eleven currently registered nodes. Each wrapper records the
start/end wall-clock timestamps and measures elapsed time with a monotonic
clock. It records only the node name, success/failure, error class, and
workflow/thread identifiers when these are present in node state or LangGraph
config. A `ContextVar` provides async-task-local correlation for Gemini calls
made inside that node without placing monitoring values into shared workflow
state.

Wrappers return the original node result unchanged and re-raise the same node
exception. They do not catch node errors for recovery or retry purposes.
LangGraph retry policy remains attached to the wrapped nodes. No event is
recorded for a node that LangGraph did not invoke.

## Aggregation

`aggregate_llm_usage` reports logical request/success/failure counts and rates,
provider-reported token totals with per-field coverage counts, requests with
unavailable or incomplete token metadata, average request latency, average
attempts, usage groups by model and operation, and caller-priced cost estimates.
Missing token values are not treated as zero; token totals sum only available
measurements, with coverage counts showing when a sum is partial.

`aggregate_node_executions` reports invocation/success/failure counts, average,
median, minimum and maximum measured duration overall and by node, plus failure
counts/shares by node. Events without duration are counted but excluded from
duration statistics. Negative durations and malformed event statuses are
rejected.

The node event schema does not record an explicit retry number. Repeated node
invocations can also result from recovery or graph routing, so aggregation does
not infer retry counts from repeated node names. Workflow-level retry counts
remain available in `WorkflowExecution` and Phase 05.4 metrics; they are not
duplicated here.

## API decision

No monitoring HTTP endpoints are added. The existing API uses client-supplied
`user_id` values and does not provide authentication. A monitoring endpoint
without a real access-control boundary could expose cross-user operational
metadata. Aggregation is available through the evaluation/service layer until
an authenticated monitoring access policy is established.

## Privacy and failure handling

Neither event model has prompt, response, original input, user ID, session ID,
embedding text, raw error message, or API key columns. Failures are represented
by exception type only. Workflow/thread IDs are optional and have no FK
constraint; no user or session identity is propagated.

Persistence failures are caught and logged with event ID and exception class,
not database error text. They do not replace Gemini results or node returns
and do not alter the original error propagation. Database writes use worker
threads and fresh sessions, but awaiting persistence can add latency to the
calling operation. A missing migration or unavailable PostgreSQL database
causes monitoring events to be dropped after a warning; the underlying
application operation continues.

## Limitations

- Token counts are provider-reported and may be absent or incomplete.
- Cost estimates depend on caller-provided, current rates and token metadata;
  they exclude taxes, credits, negotiated pricing, caching details not
  represented in rates, and provider billing adjustments.
- Node timing includes time spent in the node implementation but excludes the
  subsequent monitoring database write. It includes node-level retries as
  separate events, not as one grouped invocation.
- Events are persisted individually. The design favors isolation from
  workflow execution over high-volume batching, so write volume and database
  latency may become material at scale.
- No HTTP API is provided until monitoring access can be authenticated.

## Tests

Monitoring tests use mocked Gemini responses and SQLite/in-memory migration
checks; they do not call live Gemini, Qdrant, or PostgreSQL services.
