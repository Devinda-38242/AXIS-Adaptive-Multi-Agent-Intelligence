"""Comprehensive unit, retry, checkpoint, and recovery tests for Phase 04.4."""

import random
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TypedDict
from uuid import uuid4

import httpx
import pytest
from google.genai import errors as genai_errors
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.db.base import Base
from app.schemas.workflow import WorkflowStatus
from app.services.datasets import DatasetNotFoundError
from app.services.workflow import (
    CheckpointUnavailableError,
    PermanentWorkflowError,
    TransientWorkflowError,
    WorkflowAlreadyRunningError,
    WorkflowNotFoundError,
    WorkflowNotResumableError,
    WorkflowOwnershipError,
    WorkflowRecoveryService,
    WorkflowService,
    WorkflowStateTransitionError,
    calculate_backoff_delay,
    create_postgres_checkpointer,
    execute_with_retry,
    extract_retry_after_seconds,
    is_retryable_error,
)
from app.services.workflow.workflow_service import sanitize_workflow_input


@pytest.fixture
def db_session():
    """Isolated in-memory SQLite database for workflow metadata tests."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


class _DemoState(TypedDict, total=False):
    user_request: str
    workflow_id: str
    thread_id: str
    step_log: list[str]
    current_agent: str
    final_response: str


def _build_two_step_graph(call_log: list[str], fail_state: dict):
    """Build a small two-step LangGraph workflow for recovery testing."""

    def builder(checkpointer=None, retry_policy=None):
        g = StateGraph(_DemoState)
        node_kwargs = {"retry_policy": retry_policy} if retry_policy else {}

        async def step_one(state: _DemoState):
            call_log.append("step_one")
            return {
                "step_log": list(state.get("step_log", [])) + ["step_one"],
                "current_agent": "step_one",
            }

        async def step_two(state: _DemoState):
            call_log.append("step_two")
            if fail_state.get("fail_times", 0) > 0:
                fail_state["fail_times"] -= 1
                exc = fail_state.get("error") or TransientWorkflowError("Temporary outage")
                raise exc
            return {
                "step_log": list(state.get("step_log", [])) + ["step_two"],
                "current_agent": "response",
                "final_response": f"Completed for: {state['user_request']}",
            }

        g.add_node("step_one", step_one, **node_kwargs)
        g.add_node("step_two", step_two, **node_kwargs)
        g.set_entry_point("step_one")
        g.add_edge("step_one", "step_two")
        g.add_edge("step_two", END)
        return g.compile(checkpointer=checkpointer)

    return builder


# ---------------------------------------------------------------------------
# Identity, ownership, sanitization, and lifecycle state transitions
# ---------------------------------------------------------------------------


def test_workflow_creation_unique_ids_and_input_sanitization(db_session):
    svc = WorkflowService()
    wf1 = svc.create_workflow(
        db_session,
        user_id="user-1",
        session_id="sess-1",
        original_input={
            "user_request": "Analyse sales",
            "api_key": "SHOULD_BE_STRIPPED",
            "password": "SECRET",
        },
    )
    wf2 = svc.create_workflow(db_session, user_id="user-1", session_id="sess-1")

    assert wf1.workflow_id != wf2.workflow_id
    assert wf1.thread_id != wf2.thread_id
    assert wf1.thread_id != wf1.session_id
    assert wf1.status == WorkflowStatus.PENDING.value
    assert wf1.original_input == {"user_request": "Analyse sales"}


def test_idempotency_key_reuses_existing_workflow(db_session):
    svc = WorkflowService()
    wf1 = svc.create_workflow(
        db_session,
        user_id="user-1",
        idempotency_key="idem-abc",
    )
    wf2 = svc.create_workflow(
        db_session,
        user_id="user-1",
        idempotency_key="idem-abc",
    )
    wf_other = svc.create_workflow(
        db_session,
        user_id="user-2",
        idempotency_key="idem-abc",
    )

    assert wf1.workflow_id == wf2.workflow_id
    assert wf_other.workflow_id != wf1.workflow_id


def test_ownership_enforcement_and_not_found(db_session):
    svc = WorkflowService()
    wf = svc.create_workflow(db_session, user_id="owner")

    with pytest.raises(WorkflowOwnershipError):
        svc.get_workflow(db_session, wf.workflow_id, user_id="intruder")

    with pytest.raises(WorkflowNotFoundError):
        svc.get_workflow(db_session, "missing-id", user_id="owner")


def test_contradictory_status_transition_rejected(db_session):
    svc = WorkflowService()
    wf = svc.create_workflow(db_session, user_id="u1")
    svc.transition_status(db_session, wf.workflow_id, WorkflowStatus.RUNNING)
    svc.transition_status(db_session, wf.workflow_id, WorkflowStatus.COMPLETED)

    with pytest.raises(WorkflowStateTransitionError):
        svc.transition_status(db_session, wf.workflow_id, WorkflowStatus.RUNNING)


def test_sanitize_workflow_input_strips_nested_secrets():
    cleaned = sanitize_workflow_input(
        {
            "user_request": "hi",
            "token": "secret",
            "nested": {"authorization": "Bearer abc", "ok": 42},
        }
    )
    assert cleaned == {"user_request": "hi", "nested": {"ok": 42}}


# ---------------------------------------------------------------------------
# Stale lease detection & concurrent recovery protection
# ---------------------------------------------------------------------------


def test_stale_running_workflow_marked_interrupted(db_session):
    svc = WorkflowService()
    wf = svc.create_workflow(db_session, user_id="u1")
    svc.claim_for_execution(db_session, workflow_id=wf.workflow_id, user_id="u1", lease_seconds=5)

    future = datetime.now(UTC) + timedelta(seconds=60)
    swept = svc.mark_stale_workflows_interrupted(db_session, now=future)

    assert swept == 1
    refreshed = svc.get_workflow(db_session, wf.workflow_id, user_id="u1")
    assert refreshed.status == WorkflowStatus.INTERRUPTED.value
    assert refreshed.lease_expires_at is None
    assert svc.can_resume(db_session, wf.workflow_id, user_id="u1") is True


def test_concurrent_recovery_prevented_by_atomic_claim(db_session):
    svc = WorkflowService()
    wf = svc.create_workflow(db_session, user_id="u1")
    svc.transition_status(db_session, wf.workflow_id, WorkflowStatus.INTERRUPTED)

    claimed = svc.claim_for_execution(
        db_session,
        workflow_id=wf.workflow_id,
        user_id="u1",
        is_recovery=True,
    )
    assert claimed.status == WorkflowStatus.RUNNING.value
    assert claimed.recovery_attempts == 1

    # Second concurrent recovery attempt must fail with WorkflowAlreadyRunningError.
    with pytest.raises(WorkflowAlreadyRunningError):
        svc.claim_for_execution(
            db_session,
            workflow_id=wf.workflow_id,
            user_id="u1",
            is_recovery=True,
        )


def test_completed_and_failed_workflows_cannot_be_resumed(db_session):
    svc = WorkflowService()

    wf_done = svc.create_workflow(db_session, user_id="u1")
    svc.transition_status(db_session, wf_done.workflow_id, WorkflowStatus.RUNNING)
    svc.transition_status(db_session, wf_done.workflow_id, WorkflowStatus.COMPLETED)
    assert svc.can_resume(db_session, wf_done.workflow_id, user_id="u1") is False
    with pytest.raises(WorkflowNotResumableError):
        svc.claim_for_execution(db_session, workflow_id=wf_done.workflow_id, user_id="u1", is_recovery=True)

    wf_failed = svc.create_workflow(db_session, user_id="u1")
    svc.transition_status(db_session, wf_failed.workflow_id, WorkflowStatus.RUNNING)
    svc.transition_status(db_session, wf_failed.workflow_id, WorkflowStatus.FAILED)
    assert svc.can_resume(db_session, wf_failed.workflow_id, user_id="u1") is False
    with pytest.raises(WorkflowNotResumableError):
        svc.claim_for_execution(db_session, workflow_id=wf_failed.workflow_id, user_id="u1", is_recovery=True)


# ---------------------------------------------------------------------------
# Retry classification, backoff, jitter, and Retry-After
# ---------------------------------------------------------------------------


class _MiniModel(BaseModel):
    count: int


def test_error_classification_retryable_vs_permanent():
    assert is_retryable_error(TransientWorkflowError("temp")) is True
    assert is_retryable_error(TimeoutError("timeout")) is True
    assert is_retryable_error(ConnectionError("reset")) is True
    assert is_retryable_error(httpx.ReadTimeout("slow")) is True
    assert is_retryable_error(RuntimeError("Gemini API rate limit reached")) is True
    assert is_retryable_error(genai_errors.APIError(503, {"error": {"message": "busy"}})) is True
    assert is_retryable_error(genai_errors.APIError(429, {"error": {"message": "quota"}})) is True

    assert is_retryable_error(PermanentWorkflowError("bad")) is False
    assert is_retryable_error(ValueError("invalid")) is False
    assert is_retryable_error(TypeError("bad type")) is False
    assert is_retryable_error(KeyError("missing")) is False
    assert is_retryable_error(FileNotFoundError("no file")) is False
    assert is_retryable_error(genai_errors.APIError(400, {"error": {"message": "bad req"}})) is False

    with pytest.raises(ValidationError) as exc_info:
        _MiniModel(count="not-an-int")  # type: ignore[arg-type]
    assert is_retryable_error(exc_info.value) is False


def test_backoff_calculation_jitter_and_retry_after():
    d1 = calculate_backoff_delay(1, initial_delay=1.0, max_delay=10.0, backoff_multiplier=2.0, jitter=False)
    d2 = calculate_backoff_delay(2, initial_delay=1.0, max_delay=10.0, backoff_multiplier=2.0, jitter=False)
    d5 = calculate_backoff_delay(5, initial_delay=1.0, max_delay=10.0, backoff_multiplier=2.0, jitter=False)
    assert d1 == 1.0
    assert d2 == 2.0
    assert d5 == 10.0  # capped at max_delay

    rng = random.Random(42)
    dj = calculate_backoff_delay(2, initial_delay=1.0, max_delay=10.0, backoff_multiplier=2.0, jitter=True, rng=rng)
    assert 1.0 <= dj <= 2.0  # bounded [0.5 * base, base]

    # Retry-After respected and capped by max_delay.
    err = TransientWorkflowError("rate limited", retry_after=7.0)
    assert extract_retry_after_seconds(err) == 7.0
    da = calculate_backoff_delay(1, initial_delay=1.0, max_delay=10.0, jitter=False, retry_after=7.0)
    assert da == 7.0
    dc = calculate_backoff_delay(1, initial_delay=1.0, max_delay=5.0, jitter=False, retry_after=20.0)
    assert dc == 5.0


@pytest.mark.asyncio
async def test_execute_with_retry_succeeds_after_transient_failures():
    attempts = {"count": 0}
    recorded: list[tuple[int, float]] = []

    async def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TransientWorkflowError("Temporary blip")
        return "ok"

    async def no_sleep(_delay: float):
        return None

    result, retries_used = await execute_with_retry(
        flaky,
        max_retries=3,
        initial_delay=0.1,
        jitter=False,
        on_retry=lambda attempt, _exc, delay: recorded.append((attempt, delay)),
        sleep_func=no_sleep,
    )

    assert result == "ok"
    assert retries_used == 2
    assert len(recorded) == 2


@pytest.mark.asyncio
async def test_execute_with_retry_exhaustion_and_permanent_error():
    async def no_sleep(_delay: float):
        return None

    calls = {"n": 0}

    async def always_transient():
        calls["n"] += 1
        raise TransientWorkflowError("still down")

    with pytest.raises(TransientWorkflowError):
        await execute_with_retry(always_transient, max_retries=2, initial_delay=0.01, sleep_func=no_sleep)
    assert calls["n"] == 3  # initial + 2 retries

    perm_calls = {"n": 0}

    async def always_permanent():
        perm_calls["n"] += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        await execute_with_retry(always_permanent, max_retries=3, initial_delay=0.01, sleep_func=no_sleep)
    assert perm_calls["n"] == 1  # never retried


# ---------------------------------------------------------------------------
# Checkpoint persistence, partial-workflow recovery, and restart simulation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_workflow_recovery_skips_completed_upstream_nodes(db_session, monkeypatch):
    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 0)
    monkeypatch.setattr(settings, "WORKFLOW_INITIAL_RETRY_DELAY", 0.01)

    call_log: list[str] = []
    fail_state = {"fail_times": 1, "error": TransientWorkflowError("node 2 down")}
    checkpointer = InMemorySaver()

    svc = WorkflowService()
    recovery = WorkflowRecoveryService(
        workflow_service=svc,
        checkpointer=checkpointer,
        graph_builder=_build_two_step_graph(call_log, fail_state),
    )

    wf = svc.create_workflow(
        db_session,
        user_id="user-rec",
        original_input={"user_request": "Run report"},
    )

    with pytest.raises(TransientWorkflowError):
        await recovery.execute_workflow(
            db_session,
            workflow=wf,
            initial_state={"user_request": "Run report", "step_log": []},
        )

    assert call_log == ["step_one", "step_two"]
    after_fail = svc.get_workflow(db_session, wf.workflow_id, user_id="user-rec")
    assert after_fail.status == WorkflowStatus.INTERRUPTED.value

    # Resume from checkpoint: step_one MUST NOT re-execute!
    recovered_wf, result = await recovery.resume_workflow(
        db_session,
        workflow_id=wf.workflow_id,
        user_id="user-rec",
    )

    assert call_log == ["step_one", "step_two", "step_two"]
    assert recovered_wf.status == WorkflowStatus.COMPLETED.value
    assert recovered_wf.recovery_attempts == 1
    assert result["final_response"] == "Completed for: Run report"
    assert result["step_log"] == ["step_one", "step_two"]


@pytest.mark.asyncio
async def test_type_error_logs_safe_traceback_and_records_executing_node(
    db_session,
    monkeypatch,
    caplog,
):
    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 0)
    call_log: list[str] = []
    private_detail = "private dataset cell value"
    recovery = WorkflowRecoveryService(
        workflow_service=WorkflowService(),
        checkpointer=InMemorySaver(),
        graph_builder=_build_two_step_graph(
            call_log,
            {"fail_times": 1, "error": TypeError(private_detail)},
        ),
    )
    workflow = recovery.workflow_service.create_workflow(
        db_session,
        user_id="user-type-error",
        original_input={"user_request": "private prompt"},
    )

    with pytest.raises(TypeError):
        await recovery.execute_workflow(
            db_session,
            workflow=workflow,
            initial_state={"user_request": "private prompt", "step_log": []},
        )

    stored = recovery.get_workflow(
        db_session,
        workflow.workflow_id,
        user_id="user-type-error",
    )
    assert stored.status == WorkflowStatus.FAILED.value
    assert stored.failed_node == "step_two"
    assert "private dataset cell value" not in caplog.text
    assert "private prompt" not in caplog.text
    assert "TypeError: <details redacted>" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert "step_two" in caplog.text


@pytest.mark.asyncio
async def test_exhausted_gemini_overload_is_interrupted_and_resumable(
    db_session,
    monkeypatch,
):
    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 0)
    call_log: list[str] = []
    fail_state = {
        "fail_times": 1,
        "error": RuntimeError(
            "Gemini is temporarily overloaded. Please try again shortly."
        ),
    }
    service = WorkflowService()
    recovery = WorkflowRecoveryService(
        workflow_service=service,
        checkpointer=InMemorySaver(),
        graph_builder=_build_two_step_graph(call_log, fail_state),
    )
    workflow = service.create_workflow(
        db_session,
        user_id="user-gemini-overload",
        original_input={"user_request": "Run report"},
    )

    with pytest.raises(RuntimeError, match="temporarily overloaded"):
        await recovery.execute_workflow(
            db_session,
            workflow=workflow,
            initial_state={"user_request": "Run report", "step_log": []},
        )

    interrupted = service.get_workflow(
        db_session,
        workflow.workflow_id,
        user_id="user-gemini-overload",
    )
    assert interrupted.status == WorkflowStatus.INTERRUPTED.value
    assert interrupted.failed_node == "step_two"
    assert recovery.can_resume(
        db_session,
        workflow.workflow_id,
        user_id="user-gemini-overload",
    )

    recovered, result = await recovery.resume_workflow(
        db_session,
        workflow_id=workflow.workflow_id,
        user_id="user-gemini-overload",
    )
    assert recovered.status == WorkflowStatus.COMPLETED.value
    assert result["final_response"] == "Completed for: Run report"
    assert call_log == ["step_one", "step_two", "step_two"]


@pytest.mark.asyncio
async def test_langgraph_retries_gemini_overload_runtime_error(db_session, monkeypatch):
    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 1)
    monkeypatch.setattr(settings, "WORKFLOW_INITIAL_RETRY_DELAY", 0.01)
    monkeypatch.setattr(settings, "WORKFLOW_RETRY_JITTER", False)
    call_log: list[str] = []
    recovery = WorkflowRecoveryService(
        workflow_service=WorkflowService(),
        checkpointer=InMemorySaver(),
        graph_builder=_build_two_step_graph(
            call_log,
            {
                "fail_times": 1,
                "error": RuntimeError(
                    "Gemini is temporarily overloaded. Please try again shortly."
                ),
            },
        ),
    )
    workflow = recovery.workflow_service.create_workflow(
        db_session,
        user_id="user-gemini-retry",
        original_input={"user_request": "Run report"},
    )

    result = await recovery.execute_workflow(
        db_session,
        workflow=workflow,
        initial_state={"user_request": "Run report", "step_log": []},
    )

    assert call_log == ["step_one", "step_two", "step_two"]
    assert result["final_response"] == "Completed for: Run report"
    completed = recovery.get_workflow(
        db_session,
        workflow.workflow_id,
        user_id="user-gemini-retry",
    )
    assert completed.status == WorkflowStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_recovery_re_resolves_dataset_for_original_workflow_owner(db_session):
    class DatasetLookup:
        def __init__(self):
            self.calls: list[tuple[str, str]] = []

        def ensure_owned_dataset_available(self, _db, *, dataset_id, user_id):
            self.calls.append((dataset_id, user_id))

    class CheckpointGraph:
        refreshed_state = None
        resumed = False

        async def aget_state(self, _config):
            return SimpleNamespace(
                values={
                    "dataset_id": "dataset-owned",
                    "user_id": "stale-checkpoint-user",
                    "current_agent": "dataset_ingestion",
                    "original_df": {"old": "checkpoint dataframe"},
                },
                next=("orchestrator",),
            )

        async def aupdate_state(self, _config, values, **kwargs):
            self.refreshed_state = (values, kwargs)
            return _config

        async def ainvoke(self, input_state, *, config):
            assert input_state is None
            self.resumed = True
            return {"final_response": "Dataset workflow recovered."}

    dataset_lookup = DatasetLookup()
    graph = CheckpointGraph()
    service = WorkflowService()
    recovery = WorkflowRecoveryService(
        workflow_service=service,
        checkpointer=InMemorySaver(),
        graph_builder=lambda **_kwargs: graph,
        dataset_service=dataset_lookup,
    )
    workflow = service.create_workflow(
        db_session,
        user_id="workflow-owner",
        original_input={
            "user_request": "Analyse saved data",
            "user_id": "untrusted-input-owner",
            "dataset_id": "dataset-owned",
        },
    )

    resumed, result = await recovery.resume_workflow(
        db_session,
        workflow_id=workflow.workflow_id,
        user_id="workflow-owner",
    )

    assert dataset_lookup.calls == [("dataset-owned", "workflow-owner")]
    assert graph.refreshed_state == (
        {
            "dataset_id": "dataset-owned",
            "user_id": "workflow-owner",
            "original_df": None,
            "processed_df": None,
            "trained_model": None,
        },
        {"as_node": "dataset_ingestion"},
    )
    assert graph.resumed is True
    assert resumed.status == WorkflowStatus.COMPLETED.value
    assert result["final_response"] == "Dataset workflow recovered."


@pytest.mark.asyncio
async def test_recovery_after_dataset_deletion_fails_workflow_safely(db_session):
    class DeletedDatasetLookup:
        def ensure_owned_dataset_available(self, _db, *, dataset_id, user_id):
            assert dataset_id == "dataset-deleted"
            assert user_id == "workflow-owner"
            raise DatasetNotFoundError

    class NoCheckpointGraph:
        async def aget_state(self, _config):
            return SimpleNamespace(values={}, next=())

        async def ainvoke(self, *_args, **_kwargs):
            pytest.fail("Deleted dataset recovery must stop before graph execution.")

    service = WorkflowService()
    recovery = WorkflowRecoveryService(
        workflow_service=service,
        checkpointer=InMemorySaver(),
        graph_builder=lambda **_kwargs: NoCheckpointGraph(),
        dataset_service=DeletedDatasetLookup(),
    )
    workflow = service.create_workflow(
        db_session,
        user_id="workflow-owner",
        original_input={"user_request": "Analyse saved data", "dataset_id": "dataset-deleted"},
    )

    with pytest.raises(DatasetNotFoundError):
        await recovery.resume_workflow(
            db_session,
            workflow_id=workflow.workflow_id,
            user_id="workflow-owner",
        )

    stored = service.get_workflow(db_session, workflow.workflow_id, user_id="workflow-owner")
    assert stored.status == WorkflowStatus.FAILED.value
    assert recovery.can_resume(db_session, workflow.workflow_id, user_id="workflow-owner") is False


@pytest.mark.asyncio
async def test_permanent_error_transitions_workflow_to_failed(db_session, monkeypatch):
    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 0)
    call_log: list[str] = []
    fail_state = {"fail_times": 1, "error": ValueError("Invalid parameters")}
    recovery = WorkflowRecoveryService(
        workflow_service=WorkflowService(),
        checkpointer=InMemorySaver(),
        graph_builder=_build_two_step_graph(call_log, fail_state),
    )

    wf = recovery.workflow_service.create_workflow(db_session, user_id="u-perm")
    with pytest.raises(ValueError):
        await recovery.execute_workflow(
            db_session,
            workflow=wf,
            initial_state={"user_request": "Bad request", "step_log": []},
        )

    stored = recovery.get_workflow(db_session, wf.workflow_id, user_id="u-perm")
    assert stored.status == WorkflowStatus.FAILED.value
    assert stored.last_error_type == "ValueError"
    assert recovery.can_resume(db_session, wf.workflow_id, user_id="u-perm") is False


@pytest.mark.asyncio
async def test_simulated_backend_restart_with_postgres_checkpointer(db_session, monkeypatch):
    """
    Verify durable PostgreSQL checkpointing survives closing and reopening
    the checkpointer connection pool (simulating a full backend restart).
    """

    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 0)
    monkeypatch.setattr(settings, "WORKFLOW_INITIAL_RETRY_DELAY", 0.01)

    thread_id = f"test-restart-{uuid4()}"
    call_log_run1: list[str] = []
    fail_state_run1 = {"fail_times": 1, "error": TransientWorkflowError("Simulated crash")}

    # First "process" executes and fails at step_two after step_one is checkpointed.
    pool1, saver1 = create_postgres_checkpointer()
    try:
        svc1 = WorkflowService()
        rec1 = WorkflowRecoveryService(
            workflow_service=svc1,
            checkpointer=saver1,
            graph_builder=_build_two_step_graph(call_log_run1, fail_state_run1),
        )
        wf = svc1.create_workflow(
            db_session,
            user_id="user-pg",
            thread_id=thread_id,
            original_input={"user_request": "Postgres restart test"},
        )
        with pytest.raises(TransientWorkflowError):
            await rec1.execute_workflow(
                db_session,
                workflow=wf,
                initial_state={"user_request": "Postgres restart test", "step_log": []},
            )
    finally:
        pool1.close()

    assert call_log_run1 == ["step_one", "step_two"]

    # Second "process" opens a brand-new connection pool and resumes the thread.
    call_log_run2: list[str] = []
    fail_state_run2 = {"fail_times": 0}
    pool2, saver2 = create_postgres_checkpointer()
    try:
        rec2 = WorkflowRecoveryService(
            workflow_service=WorkflowService(),
            checkpointer=saver2,
            graph_builder=_build_two_step_graph(call_log_run2, fail_state_run2),
        )
        resumed_wf, result = await rec2.resume_workflow(
            db_session,
            workflow_id=wf.workflow_id,
            user_id="user-pg",
        )
        # Cleanup test checkpoint thread from Postgres.
        saver2.delete_thread(thread_id)
    finally:
        pool2.close()

    assert call_log_run2 == ["step_two"]  # step_one was NOT re-run after restart!
    assert resumed_wf.status == WorkflowStatus.COMPLETED.value
    assert result["final_response"] == "Completed for: Postgres restart test"


@pytest.mark.asyncio
async def test_missing_checkpoint_and_no_original_input_handled(db_session):
    svc = WorkflowService()
    wf = svc.create_workflow(db_session, user_id="u1", original_input=None)
    svc.transition_status(db_session, wf.workflow_id, WorkflowStatus.INTERRUPTED)

    recovery = WorkflowRecoveryService(
        workflow_service=svc,
        checkpointer=InMemorySaver(),
        graph_builder=_build_two_step_graph([], {"fail_times": 0}),
    )

    with pytest.raises(CheckpointUnavailableError):
        await recovery.resume_workflow(db_session, workflow_id=wf.workflow_id, user_id="u1")

    refreshed = svc.get_workflow(db_session, wf.workflow_id, user_id="u1")
    assert refreshed.status == WorkflowStatus.INTERRUPTED.value
    assert refreshed.last_error_type == "CheckpointUnavailableError"


def test_thread_isolation_between_independent_workflows(db_session):
    svc = WorkflowService()
    wf_a = svc.create_workflow(db_session, user_id="user-a", original_input={"user_request": "A"})
    wf_b = svc.create_workflow(db_session, user_id="user-b", original_input={"user_request": "B"})

    assert wf_a.workflow_id != wf_b.workflow_id
    assert wf_a.thread_id != wf_b.thread_id
    assert svc.get_workflow(db_session, wf_a.workflow_id, user_id="user-a").original_input == {"user_request": "A"}
    assert svc.get_workflow(db_session, wf_b.workflow_id, user_id="user-b").original_input == {"user_request": "B"}
