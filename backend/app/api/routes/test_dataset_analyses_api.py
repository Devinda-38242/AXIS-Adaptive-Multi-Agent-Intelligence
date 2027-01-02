from io import BytesIO
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agentic import dataset_context
from app.agentic.dataset_intelligence_graph import build_dataset_intelligence_graph
from app.api.routes import dataset_analyses as analysis_route
from app.db import Base
from app.db.models import DatasetAnalysisRun, User, WorkflowExecution
from app.db.session import get_db
from app.main import app
from app.security.auth import get_current_user, require_csrf
from app.services.datasets import DatasetService
from app.services.workflow import (
    WorkflowRecoveryService,
    WorkflowService,
    create_postgres_checkpointer,
)


@pytest.fixture
def analysis_api(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with session_factory() as db:
        db.add_all(
            [
                User(id="analysis-owner", email="analysis-owner@example.test", full_name="Owner", password_hash="unused"),
                User(id="analysis-other", email="analysis-other@example.test", full_name="Other", password_hash="unused"),
            ]
        )
        db.commit()
    active_user = {"id": "analysis-owner"}

    def override_db():
        with session_factory() as db:
            yield db

    def override_user():
        with session_factory() as db:
            return db.get(User, active_user["id"])

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    app.dependency_overrides[require_csrf] = lambda: None
    monkeypatch.setattr(
        "app.services.datasets.dataset_service.settings.DATASET_STORAGE_DIR",
        str(tmp_path / "datasets"),
    )
    monkeypatch.setattr(dataset_context, "SessionLocal", session_factory)
    monkeypatch.setattr(
        analysis_route,
        "workflow_service",
        WorkflowService(),
    )
    monkeypatch.setattr(analysis_route, "SessionLocal", session_factory)
    monkeypatch.setattr(
        analysis_route,
        "_recovery_service",
        lambda: WorkflowRecoveryService(
            workflow_service=analysis_route.workflow_service,
            checkpointer=InMemorySaver(),
            graph_builder=build_dataset_intelligence_graph,
            dataset_service=DatasetService(),
        ),
    )
    client = TestClient(app)
    try:
        yield client, session_factory, active_user
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _upload_sales(client: TestClient) -> str:
    contents = pd.DataFrame(
        {
            "order_id": ["o-1", "o-2", "o-3"],
            "revenue": [100, 200, 150],
            "profit": [20, 50, 30],
        }
    ).to_csv(index=False)
    response = client.post(
        "/api/v1/datasets",
        files={"file": ("sales.csv", contents.encode(), "text/csv")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_analysis_is_authenticated_persisted_and_retrievable(analysis_api):
    client, session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)

    response = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    )

    assert response.status_code == 202
    queued = response.json()
    assert queued["status"] == "PENDING"
    run = client.get(f"/api/v1/dataset-analyses/{queued['id']}").json()
    assert run["status"] == "COMPLETED"
    assert run["execution_mode"] == "deterministic"
    assert run["result"]["dataset_type"] == "mixed_business"
    assert run["result"]["kpis"]
    assert run["result"]["charts"]
    assert run["result"]["ai_status"] == "not_requested"
    detail = client.get(f"/api/v1/dataset-analyses/{run['id']}")
    history = client.get(f"/api/v1/datasets/{dataset_id}/analyses")
    catalogue = client.get("/api/v1/datasets")
    assert detail.json()["id"] == run["id"]
    assert history.json()["total"] == 1
    assert client.get("/api/v1/dataset-analyses/summary").json() == {
        "completed_total": 1
    }
    assert catalogue.json()["items"][0]["latest_analysis_id"] == run["id"]
    assert catalogue.json()["items"][0]["latest_analysis_status"] == "COMPLETED"

    with session_factory() as db:
        stored_run = db.get(DatasetAnalysisRun, run["id"])
        workflow = db.get(WorkflowExecution, run["workflow_id"])
        assert stored_run.result["profile"]["dataset_overview"]["row_count"] == 3
        assert workflow.status == "COMPLETED"
        assert workflow.original_input["dataset_id"] == dataset_id


def test_analysis_summary_is_scoped_to_authenticated_user(analysis_api):
    client, _session_factory, active_user = analysis_api
    dataset_id = _upload_sales(client)
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    ).json()
    assert client.get(f"/api/v1/dataset-analyses/{started['id']}").json()["status"] == "COMPLETED"

    active_user["id"] = "analysis-other"
    assert client.get("/api/v1/dataset-analyses/summary").json() == {
        "completed_total": 0
    }


def test_analysis_rejects_other_users_dataset_and_run(analysis_api):
    client, _session_factory, active_user = analysis_api
    dataset_id = _upload_sales(client)
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    ).json()

    active_user["id"] = "analysis-other"
    denied = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    )
    hidden_run = client.get(f"/api/v1/dataset-analyses/{started['id']}")
    assert denied.status_code == 404
    assert hidden_run.status_code == 404


def test_missing_dataset_analysis_history_returns_not_found(analysis_api):
    client, _session_factory, _active_user = analysis_api

    response = client.get("/api/v1/datasets/missing-dataset/analyses")

    assert response.status_code == 404


def test_interrupted_workflow_reconciles_analysis_status(analysis_api):
    client, session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    ).json()
    with session_factory() as db:
        run = db.get(DatasetAnalysisRun, started["id"])
        workflow = db.get(WorkflowExecution, run.workflow_id)
        run.status = "RUNNING"
        workflow.status = "INTERRUPTED"
        db.commit()

    response = client.get(f"/api/v1/dataset-analyses/{started['id']}")

    assert response.json()["status"] == "INTERRUPTED"
    assert response.json()["error_message"] is not None


def test_concurrent_resume_keeps_analysis_recoverable(analysis_api):
    client, session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    ).json()
    with session_factory() as db:
        run = db.get(DatasetAnalysisRun, started["id"])
        workflow = db.get(WorkflowExecution, run.workflow_id)
        run.status = "INTERRUPTED"
        workflow.status = "RUNNING"
        db.commit()

    response = client.post(
        f"/api/v1/dataset-analyses/{started['id']}/resume",
    )

    assert response.status_code == 409
    with session_factory() as db:
        assert db.get(DatasetAnalysisRun, started["id"]).status == "INTERRUPTED"


def test_xlsx_analysis_uses_managed_dataset_and_serializes_checkpoint_state(analysis_api):
    client, _session_factory, _active_user = analysis_api
    content = BytesIO()
    pd.DataFrame(
        {"region": ["North", "South", "North"], "units": [5, 2, 7]}
    ).to_excel(content, index=False, engine="openpyxl")
    uploaded = client.post(
        "/api/v1/datasets",
        files={
            "file": (
                "inventory.xlsx",
                content.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert uploaded.status_code == 201
    started = client.post(
        f"/api/v1/datasets/{uploaded.json()['id']}/analyses",
        json={"execution_mode": "deterministic"},
    )
    assert started.status_code == 202
    run = client.get(f"/api/v1/dataset-analyses/{started.json()['id']}").json()
    assert run["status"] == "COMPLETED"
    assert run["result"]["profile"]["dataset_overview"]["row_count"] == 3
    assert JsonPlusSerializer().dumps_typed(run["result"])[0]


@pytest.mark.asyncio
async def test_dataset_intelligence_graph_checkpoint_contains_only_serializable_state(
    analysis_api,
):
    client, _session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)
    graph = build_dataset_intelligence_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "dataset-intelligence-checkpoint"}}

    state = await graph.ainvoke(
        {
            "user_request": "Analyse managed dataset",
            "user_id": "analysis-owner",
            "dataset_id": dataset_id,
            "analysis_run_id": "analysis-checkpoint",
            "execution_mode": "deterministic",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        },
        config=config,
    )
    snapshot = await graph.aget_state(config)

    assert state["analysis_result"]["execution_mode"] == "deterministic"
    assert not _contains_dataframe_or_estimator(snapshot.values)
    assert JsonPlusSerializer().dumps_typed(snapshot.values)[0]


@pytest.mark.asyncio
async def test_dataset_intelligence_state_round_trips_through_postgres_checkpointer(
    analysis_api,
):
    client, _session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)
    thread_id = f"dataset-intelligence-{uuid4()}"
    config = {"configurable": {"thread_id": thread_id}}
    pool, saver = create_postgres_checkpointer()
    try:
        graph = build_dataset_intelligence_graph(checkpointer=saver)
        result = await graph.ainvoke(
            {
                "user_request": "Analyse managed dataset",
                "user_id": "analysis-owner",
                "dataset_id": dataset_id,
                "analysis_run_id": "analysis-postgres-checkpoint",
                "execution_mode": "deterministic",
                "tool_results": [],
                "execution_trace": [],
                "errors": [],
            },
            config=config,
        )
        snapshot = await graph.aget_state(config)

        assert result["analysis_result"]["execution_mode"] == "deterministic"
        assert snapshot.values["dataset_id"] == dataset_id
        assert not _contains_dataframe_or_estimator(snapshot.values)
    finally:
        saver.delete_thread(thread_id)
        pool.close()


def test_deterministic_api_run_does_not_call_llm(monkeypatch, analysis_api):
    client, _session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)

    def forbidden_llm():
        raise AssertionError("deterministic analysis must not initialize an LLM")

    monkeypatch.setattr(
        "app.agentic.dataset_intelligence_graph.get_llm_service",
        forbidden_llm,
    )
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    )
    run = client.get(f"/api/v1/dataset-analyses/{started.json()['id']}").json()
    assert started.status_code == 202
    assert run["status"] == "COMPLETED"
    assert run["result"]["execution_mode"] == "deterministic"


def test_failed_analysis_is_persisted_with_safe_error(monkeypatch, analysis_api):
    client, session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)

    def fail(_self, _frame):
        raise ValueError("private source detail")

    monkeypatch.setattr(
        "app.services.datasets.intelligence_service.DatasetIntelligenceService.analyze",
        fail,
    )
    started = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "deterministic"},
    )
    assert started.status_code == 202
    failed = client.get(f"/api/v1/dataset-analyses/{started.json()['id']}").json()
    assert failed["status"] == "FAILED"
    assert "private source detail" not in str(failed)
    with session_factory() as db:
        stored = db.get(DatasetAnalysisRun, failed["id"])
        assert stored.status == "FAILED"
        assert stored.error_code == "ValueError"


def test_ai_enhancement_failure_keeps_deterministic_analysis(monkeypatch, analysis_api):
    client, _session_factory, _active_user = analysis_api
    dataset_id = _upload_sales(client)

    def unavailable_llm():
        raise RuntimeError("provider detail must not reach response")

    monkeypatch.setattr(
        "app.agentic.dataset_intelligence_graph.get_llm_service",
        unavailable_llm,
    )
    response = client.post(
        f"/api/v1/datasets/{dataset_id}/analyses",
        json={"execution_mode": "ai_enhanced"},
    )

    assert response.status_code == 202
    result = client.get(
        f"/api/v1/dataset-analyses/{response.json()['id']}"
    ).json()
    assert result["status"] == "COMPLETED"
    assert result["result"]["ai_status"] == "unavailable"
    assert result["result"]["kpis"]
    assert "provider detail" not in response.text


def _contains_dataframe_or_estimator(value):
    if isinstance(value, pd.DataFrame):
        return True
    if isinstance(value, dict):
        return any(_contains_dataframe_or_estimator(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_dataframe_or_estimator(item) for item in value)
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return False
    return callable(getattr(value, "predict", None))
