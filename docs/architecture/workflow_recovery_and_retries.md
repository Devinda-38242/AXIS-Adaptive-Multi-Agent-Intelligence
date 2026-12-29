# AXIS — Phase 04.4: Workflow Recovery & Retries

This document describes the durable workflow checkpointing, retry handling, stale execution detection, concurrency protection, and recovery architecture implemented in AXIS Phase 04.4.

## Architecture Overview

AXIS separates persistence into three distinct responsibilities:

| Concern | Storage | Owner |
| --- | --- | --- |
| Conversation & persistent user memories *(Phase 04.2)* | `conversations`, `messages`, `memories` | `ConversationService`, `MessageService`, `MemoryService` |
| Durable LangGraph state snapshots & resume cursor | LangGraph Postgres tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) | `CheckpointManager` (`langgraph-checkpoint-postgres` + `psycopg_pool.ConnectionPool`) |
| Workflow execution metadata, status, leases & idempotency flags | `workflow_executions` (Alembic migration `f7a2c91e4b30`) | `WorkflowService`, `WorkflowRecoveryService` |

> **Windows Event Loop Compatibility:** `PostgresSaver` with `psycopg_pool.ConnectionPool` is used because `psycopg` async pools do not support Windows `ProactorEventLoop`. `PostgresSaver` natively implements LangGraph's async checkpoint methods (`aget_tuple`, `aput`, etc.) and works identically on Windows, Linux, and macOS.

## Execution & Recovery Lifecycle

```text
PENDING -> RUNNING -> (automatic node-level RetryPolicy on transient errors)
                   -> COMPLETED
                   -> INTERRUPTED (transient exhaustion, crash, stale lease, or checkpoint outage)
                   -> FAILED (permanent/non-retryable error or recovery attempts exhausted)

INTERRUPTED / PENDING -> (atomic DB claim + checkpoint resume) -> RUNNING -> COMPLETED
```

### Verified LangGraph 1.3.5 Resumption Semantics
- When a node fails after upstream nodes complete, `graph.aget_state(config)` returns the saved `values` and pending `next` node tuple.
- Resuming calls `graph.ainvoke(None, config={"configurable": {"thread_id": ...}})`, continuing from the failed/next node **without re-executing completed upstream nodes**.
- If interruption occurred before the first checkpoint was written, `WorkflowRecoveryService` falls back to the sanitized `original_input` persisted in `workflow_executions`.

### Stale Execution Detection & Concurrency Protection
- Active `RUNNING` / `RETRYING` workflows carry `heartbeat_at` and `lease_expires_at` timestamps (`WORKFLOW_LEASE_TIMEOUT_SECONDS`).
- On FastAPI startup (and during claim checks), expired leases are transitioned to `INTERRUPTED` so backend restarts never leave workflows stuck in `RUNNING`.
- Both execution and recovery claims use an atomic conditional database `UPDATE ... WHERE workflow_id = :wid AND user_id = :uid AND status IN ('INTERRUPTED', 'PENDING')`. Concurrent callers receive `WorkflowAlreadyRunningError` (HTTP `409`).

## Retry Behaviour

### Retryable Failures
- `TransientWorkflowError`, `TimeoutError`, `ConnectionError`, `httpx.TimeoutException`, `httpx.NetworkError`, SQLAlchemy `OperationalError` / `TimeoutError`.
- Google GenAI `APIError` and HTTP responses with status codes `429`, `500`, `502`, `503`, `504`.
- `RuntimeError` messages indicating temporary overload, rate limiting, timeouts, or connection resets.

### Non-Retryable Failures
- `PermanentWorkflowError`, `pydantic.ValidationError`, `ValueError`, `TypeError`, `KeyError`, `AttributeError`, `NotImplementedError`, `PermissionError`, `FileNotFoundError`, and HTTP 4xx errors other than `429`.

### Backoff Strategy
- Exponential backoff: `min(max_delay, initial_delay * (multiplier ** (attempt - 1)))`.
- Respects `Retry-After` headers (numeric seconds or HTTP-date), capped by `WORKFLOW_MAX_RETRY_DELAY`.
- Optional bounded multiplicative jitter (`[0.5, 1.0]`) when `WORKFLOW_RETRY_JITTER=True`.

## Recovery APIs

All endpoints are mounted under `/api/v1` and enforce ownership via the existing client-supplied `user_id` convention (not authenticated identity):

### `GET /api/v1/workflows/{workflow_id}?user_id={user_id}`
Returns detailed workflow execution metadata (`workflow_id`, `thread_id`, `status`, `current_stage`, `failed_node`, `retry_count`, `recovery_attempts`, `resumable`, `execution_history`, idempotency flags, timestamps). Raw internal checkpoint payloads and `original_input` are not exposed.

### `GET /api/v1/workflows/{workflow_id}/status?user_id={user_id}`
Returns a lightweight status summary.

### `POST /api/v1/workflows/{workflow_id}/resume`
Request body:
```json
{ "user_id": "user-123" }
```
Response (`200 OK`):
```json
{
  "workflow_id": "...",
  "thread_id": "wf-...",
  "user_id": "user-123",
  "status": "COMPLETED",
  "current_stage": "response",
  "recovery_attempts": 1,
  "response": "...",
  "message": "Workflow resumed and completed successfully."
}
```
Error codes: `403` (wrong user), `404` (not found), `409` (already completed, permanently failed, or currently running), `422` (invalid payload), `503` (checkpoint/database unavailable).

## Configuration

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `WORKFLOW_CHECKPOINT_ENABLED` | `True` | Enable durable PostgreSQL LangGraph checkpointing. |
| `WORKFLOW_RECOVERY_ENABLED` | `True` | Enable workflow resumption and stale-lease recovery. |
| `WORKFLOW_MAX_RETRIES` | `3` | Maximum automatic retry attempts per transient failure. |
| `WORKFLOW_INITIAL_RETRY_DELAY` | `0.5` | Initial exponential backoff delay (seconds). |
| `WORKFLOW_MAX_RETRY_DELAY` | `30.0` | Maximum backoff delay cap (seconds). |
| `WORKFLOW_RETRY_BACKOFF_MULTIPLIER` | `2.0` | Exponential backoff multiplier. |
| `WORKFLOW_RETRY_JITTER` | `True` | Enable randomized jitter to avoid retry storms. |
| `WORKFLOW_LEASE_TIMEOUT_SECONDS` | `300` | Lease duration before a `RUNNING` workflow is treated as stale. |

## Idempotency & Known Limitations

- **Message & memory side effects**: `user_message_persisted`, `assistant_message_persisted`, and `memory_extracted` flags on `workflow_executions` prevent duplicate message writes and repeated memory extraction during recovery.
- **No exactly-once guarantee for external APIs**: LangGraph checkpointing cannot guarantee exactly-once delivery for external LLM or HTTP calls; a node interrupted mid-request may re-issue that external call upon retry/recovery.
- **Development identity model**: `user_id` is client-supplied and is **not** authenticated identity.
- **Human approval checkpoints (Phase 04.3)**: Intentionally deferred and not implemented in this phase.
