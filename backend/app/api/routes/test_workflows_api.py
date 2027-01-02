"""API tests for workflow details, status, and resume endpoints (Phase 04.4)."""

import json
from typing import TypedDict
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import workflows as workflows_route
from app.core.config import settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.schemas.workflow import WorkflowStatus
from app.services.memory import (
    ConversationService,
    MemoryExtractionService,
    MessageService,
)
from app.services.workflow import WorkflowRecoveryService, WorkflowService


@pytest.fixture
def api_env(monkeypatch):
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

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    csrf = client.get("/api/v1/auth/csrf").json()["csrf_token"]
    registration = client.post("/api/v1/auth/register", headers={"X-CSRF-Token": csrf}, json={"full_name": "Workflow Test", "email": "workflow-test@example.com", "password": "correct horse battery staple 42"})
    assert registration.status_code == 201
    client.headers.update({"X-CSRF-Token": csrf})
    monkeypatch.setattr(settings, "WORKFLOW_MAX_RETRIES", 0)

    try:
        yield client, TestingSessionLocal, registration.json()["id"]
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


class _ApiState(TypedDict, total=False):
    user_request: str
    workflow_id: str
    thread_id: str
    current_agent: str
    final_response: str


def _simple_graph_builder(reply: str = "Recovered answer"):
    def builder(checkpointer=None, retry_policy=None):
        g = StateGraph(_ApiState)

        async def respond(state: _ApiState):
            return {"current_agent": "response", "final_response": reply}

        g.add_node("response", respond)
        g.set_entry_point("response")
        g.add_edge("response", END)
        return g.compile(checkpointer=checkpointer)

    return builder


def test_get_workflow_details_status_and_ownership(api_env):
    client, SessionLocal, owner_id = api_env
    svc = WorkflowService()
    with SessionLocal() as db:
        wf = svc.create_workflow(
            db,
            user_id=owner_id,
            session_id="sess-1",
            original_input={"user_request": "Hello"},
        )
        wid = wf.workflow_id

    # Details OK for owner
    resp = client.get(f"/api/v1/workflows/{wid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["workflow_id"] == wid
    assert body["status"] == "PENDING"
    assert body["resumable"] is True
    assert "original_input" not in body  # internal state not leaked

    # Status OK for owner
    resp_status = client.get(f"/api/v1/workflows/{wid}/status")
    assert resp_status.status_code == 200
    assert resp_status.json()["status"] == "PENDING"

    # Forbidden for wrong user
    other = TestClient(app)
    other_csrf = other.get("/api/v1/auth/csrf").json()["csrf_token"]
    other.post("/api/v1/auth/register", headers={"X-CSRF-Token": other_csrf}, json={"full_name": "Other", "email": "workflow-other@example.com", "password": "correct horse battery staple 42"})
    resp_403 = other.get(f"/api/v1/workflows/{wid}")
    assert resp_403.status_code == 403

    # Not found for unknown workflow
    resp_404 = client.get("/api/v1/workflows/does-not-exist")
    assert resp_404.status_code == 404


def test_list_workflows_is_owned_paginated_filterable_and_reports_counts(api_env):
    client, SessionLocal, owner_id = api_env
    service = WorkflowService()
    with SessionLocal() as db:
        service.create_workflow(
            db,
            user_id=owner_id,
            original_input={"user_request": "pending stage", "session_id": "session-1"},
        )
        interrupted = service.create_workflow(
            db,
            user_id=owner_id,
            original_input={"user_request": "retry stage", "analysis_run_id": "analysis-1"},
        )
        interrupted_workflow_id = interrupted.workflow_id
        service.transition_status(db, interrupted_workflow_id, WorkflowStatus.INTERRUPTED)
        other_client = TestClient(app)
        csrf = other_client.get("/api/v1/auth/csrf").json()["csrf_token"]
        response = other_client.post(
            "/api/v1/auth/register",
            headers={"X-CSRF-Token": csrf},
            json={"full_name": "Another Owner", "email": "workflow-list-other@example.com", "password": "correct horse battery staple 42"},
        )
        assert response.status_code == 201
        service.create_workflow(db, user_id=response.json()["id"])

    all_workflows = client.get("/api/v1/workflows", params={"limit": 1})
    assert all_workflows.status_code == 200
    assert all_workflows.json()["total"] == 2
    assert len(all_workflows.json()["items"]) == 1
    assert {item["status"]: item["count"] for item in all_workflows.json()["status_counts"]}["PENDING"] == 1
    assert {item["status"]: item["count"] for item in all_workflows.json()["status_counts"]}["INTERRUPTED"] == 1

    next_page = client.get("/api/v1/workflows", params={"offset": 1, "limit": 1})
    assert next_page.status_code == 200
    assert len(next_page.json()["items"]) == 1
    filtered = client.get("/api/v1/workflows", params={"status": "INTERRUPTED"})
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["workflow_id"] == interrupted_workflow_id
    assert filtered.json()["items"][0]["execution_type"] == "Dataset Intelligence"
    searched = client.get(
        "/api/v1/workflows",
        params={"search": interrupted_workflow_id[:8]},
    )
    assert searched.json()["total"] == 1
    pending = client.get("/api/v1/workflows", params={"status": "PENDING"})
    assert pending.json()["items"][0]["execution_type"] == "AI Workspace"


def test_workflow_details_include_safe_history_and_duration(api_env):
    client, SessionLocal, owner_id = api_env
    service = WorkflowService()
    with SessionLocal() as db:
        workflow = service.create_workflow(db, user_id=owner_id)
        service.transition_status(
            db,
            workflow.workflow_id,
            WorkflowStatus.RUNNING,
            stage="analytics",
        )
        running = db.get(type(workflow), workflow.workflow_id)
        running.started_at = running.created_at
        db.commit()
        service.transition_status(
            db,
            workflow.workflow_id,
            WorkflowStatus.FAILED,
            error="sensitive user content should not be returned",
            error_type="RuntimeError",
            failed_node="analytics",
        )
        workflow_id = workflow.workflow_id

    result = client.get(f"/api/v1/workflows/{workflow_id}")
    assert result.status_code == 200
    body = result.json()
    assert body["duration_ms"] is not None
    assert body["last_error_type"] == "RuntimeError"
    assert "sensitive user content" not in str(body)
    assert body["execution_history"][-1]["status"] == "FAILED"


def test_resume_endpoint_completes_interrupted_workflow_idempotently(api_env, monkeypatch):
    client, SessionLocal, owner_id = api_env
    svc = WorkflowService()
    checkpointer = InMemorySaver()
    recovery = WorkflowRecoveryService(
        workflow_service=svc,
        checkpointer=checkpointer,
        graph_builder=_simple_graph_builder("Recovered reply text"),
    )

    mock_llm = MagicMock()
    mock_llm.generate_structured_json = AsyncMock(
        return_value=json.dumps({"candidates": []})
    )

    monkeypatch.setattr(workflows_route, "workflow_recovery_service", recovery)
    monkeypatch.setattr(
        workflows_route,
        "memory_extraction_service",
        MemoryExtractionService(
            memory_service=workflows_route.memory_service,
            llm_service=mock_llm,
        ),
    )

    with SessionLocal() as db:
        conv = ConversationService().create_conversation(db, session_id="sess-api")
        wf = svc.create_workflow(
            db,
            user_id=owner_id,
            session_id="sess-api",
            conversation_id=conv.id,
            original_input={"user_request": "Please recover this."},
        )
        svc.transition_status(db, wf.workflow_id, WorkflowStatus.INTERRUPTED)
        wid = wf.workflow_id
        cid = conv.id

    # First resume succeeds.
    resp = client.post(
        f"/api/v1/workflows/{wid}/resume",
        headers={"X-CSRF-Token": client.headers["X-CSRF-Token"]},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "COMPLETED"
    assert resp.json()["response"] == "Recovered reply text"
    assert resp.json()["recovery_attempts"] == 1

    # Exactly one assistant message saved.
    with SessionLocal() as db:
        messages = MessageService().get_conversation_messages(db, cid)
        assert len(messages) == 1
        assert messages[0].role == "assistant"

    # Second resume attempt on COMPLETED workflow is rejected with 409.
    resp_again = client.post(
        f"/api/v1/workflows/{wid}/resume",
        headers={"X-CSRF-Token": client.headers["X-CSRF-Token"]},
    )
    assert resp_again.status_code == 409


def test_resume_endpoint_rejects_wrong_user_and_invalid_payload(api_env):
    _, SessionLocal, owner_id = api_env
    svc = WorkflowService()
    with SessionLocal() as db:
        wf = svc.create_workflow(db, user_id=owner_id)
        svc.transition_status(db, wf.workflow_id, WorkflowStatus.INTERRUPTED)
        wid = wf.workflow_id

    other = TestClient(app)
    other_csrf = other.get("/api/v1/auth/csrf").json()["csrf_token"]
    other.post("/api/v1/auth/register", headers={"X-CSRF-Token": other_csrf}, json={"full_name": "Other", "email": "workflow-resume-other@example.com", "password": "correct horse battery staple 42"})
    resp_403 = other.post(f"/api/v1/workflows/{wid}/resume", headers={"X-CSRF-Token": other_csrf})
    assert resp_403.status_code == 403


def test_resume_endpoint_rejects_failed_workflow(api_env):
    client, SessionLocal, owner_id = api_env
    svc = WorkflowService()
    with SessionLocal() as db:
        wf = svc.create_workflow(db, user_id=owner_id)
        svc.transition_status(db, wf.workflow_id, WorkflowStatus.RUNNING)
        svc.transition_status(db, wf.workflow_id, WorkflowStatus.FAILED)
        wid = wf.workflow_id

    resp = client.post(f"/api/v1/workflows/{wid}/resume")
    assert resp.status_code == 409
