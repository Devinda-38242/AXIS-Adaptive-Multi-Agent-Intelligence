from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import User, WorkflowExecution, WorkflowNodeExecutionEvent
from app.db.session import get_db
from app.main import app
from app.security.auth import get_current_user
from app.services.workflow import WorkflowService


@pytest.fixture
def agents_api():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with session_factory() as db:
        db.add_all(
            [
                User(
                    id="agent-owner",
                    email="agent-owner@example.test",
                    full_name="Owner",
                    password_hash="unused",
                ),
                User(
                    id="agent-other",
                    email="agent-other@example.test",
                    full_name="Other",
                    password_hash="unused",
                ),
            ]
        )
        db.commit()
    active_user = {"id": "agent-owner"}

    def override_db():
        with session_factory() as db:
            yield db

    def override_user():
        with session_factory() as db:
            return db.get(User, active_user["id"])

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    client = TestClient(app)
    try:
        yield client, session_factory, active_user, override_user
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _record_node_execution(
    db,
    *,
    workflow: WorkflowExecution,
    node_name: str,
    status: str,
    duration_ms: float,
    started_at: datetime,
) -> None:
    db.add(
        WorkflowNodeExecutionEvent(
            workflow_id=workflow.workflow_id,
            thread_id=workflow.thread_id,
            node_name=node_name,
            status=status,
            duration_ms=duration_ms,
            started_at=started_at,
            completed_at=started_at + timedelta(milliseconds=duration_ms),
        )
    )


def test_agent_centre_reports_registry_owned_execution_metrics_and_graph(agents_api):
    client, session_factory, _active_user, _override_user = agents_api
    now = datetime.now(UTC)
    with session_factory() as db:
        service = WorkflowService()
        successful = service.create_workflow(db, user_id="agent-owner")
        failed = service.create_workflow(db, user_id="agent-owner")
        other_user = service.create_workflow(db, user_id="agent-other")
        successful.status = "COMPLETED"
        failed.status = "FAILED"
        other_user.status = "COMPLETED"
        _record_node_execution(
            db,
            workflow=successful,
            node_name="analytics",
            status="succeeded",
            duration_ms=12,
            started_at=now - timedelta(minutes=2),
        )
        _record_node_execution(
            db,
            workflow=failed,
            node_name="analytics",
            status="failed",
            duration_ms=18,
            started_at=now - timedelta(minutes=1),
        )
        _record_node_execution(
            db,
            workflow=other_user,
            node_name="prediction",
            status="succeeded",
            duration_ms=100,
            started_at=now,
        )
        db.commit()

    response = client.get("/api/v1/agents")

    assert response.status_code == 200
    body = response.json()
    assert body["overview"] == {
        "registered_specialist_agents": 7,
        "available_agents": None,
        "currently_executing_agents": None,
        "completed_agent_executions": 1,
        "failed_agent_executions": 1,
        "total_agent_executions": 2,
        "metrics_window_days": 30,
    }
    assert {agent["id"] for agent in body["agents"]} == {
        "data_understanding",
        "data_processing",
        "analytics",
        "prediction",
        "visualization",
        "research",
        "reporting",
    }
    analytics = next(agent for agent in body["agents"] if agent["id"] == "analytics")
    assert analytics["registration_status"] == "registered"
    assert analytics["availability_status"] == "unknown"
    assert analytics["current_execution_status"] == "unknown"
    assert analytics["evaluation_status"] == "not_measured"
    assert analytics["performance"] == {
        "execution_count": 2,
        "successful_executions": 1,
        "failed_executions": 1,
        "measured_duration_count": 2,
        "average_duration_ms": 15,
        "median_duration_ms": 15,
        "minimum_duration_ms": 12,
        "maximum_duration_ms": 18,
    }
    assert [item["outcome"] for item in analytics["recent_executions"]] == [
        "FAILED",
        "COMPLETED",
    ]
    assert all("error_type" not in item for item in body["recent_executions"])

    nodes = {node["id"]: node for node in body["graph"]["nodes"]}
    edges = {(edge["source"], edge["target"]) for edge in body["graph"]["edges"]}
    assert nodes["analytics"]["category"] == "specialist"
    assert nodes["orchestrator"]["category"] == "orchestration"
    assert ("dataset_ingestion", "orchestrator") in edges
    assert ("orchestrator", "rag_retrieval") in edges
    assert ("rag_retrieval", "analytics") in edges
    assert ("analytics", "data_processing") in edges
    assert ("reporting", "response") in edges
    assert ("analytics", "analytics") not in edges
    assert ("rag_retrieval", "reporting") not in edges

    active_user = agents_api[2]
    active_user["id"] = "agent-other"
    other_response = client.get("/api/v1/agents").json()
    assert other_response["overview"]["total_agent_executions"] == 1
    prediction = next(
        agent for agent in other_response["agents"] if agent["id"] == "prediction"
    )
    assert prediction["performance"]["successful_executions"] == 1


def test_agent_centre_requires_an_authenticated_session(agents_api):
    client, _session_factory, _active_user, override_user = agents_api
    app.dependency_overrides.pop(get_current_user)
    try:
        response = client.get("/api/v1/agents")
    finally:
        app.dependency_overrides[get_current_user] = override_user

    assert response.status_code == 401
