import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agentic import dataset_context
from app.agentic.graph import build_axis_graph
from app.agentic.nodes import dataset_ingestion_node
from app.api.routes import chat as chat_route
from app.db.base import Base
from app.db.models import User, WorkflowExecution
from app.db.session import get_db
from app.main import app
from app.security.auth import get_current_user, require_csrf
from app.services.workflow import create_postgres_checkpointer


@pytest.fixture
def chat_dataset_api(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    Base.metadata.create_all(engine)
    with session_factory() as db:
        db.add_all(
            [
                User(id="dataset-chat-owner", email="dataset-chat-owner@example.test", full_name="Owner", password_hash="unused"),
                User(id="dataset-chat-other", email="dataset-chat-other@example.test", full_name="Other", password_hash="unused"),
            ]
        )
        db.commit()
    user_id = {"value": "dataset-chat-owner"}

    def override_db():
        with session_factory() as db:
            yield db

    def override_user():
        with session_factory() as db:
            return db.get(User, user_id["value"])

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    app.dependency_overrides[require_csrf] = lambda: None
    monkeypatch.setattr("app.services.datasets.dataset_service.settings.DATASET_STORAGE_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(dataset_ingestion_node, "SessionLocal", session_factory)
    monkeypatch.setattr(dataset_context, "SessionLocal", session_factory)
    client = TestClient(app)
    try:
        yield client, session_factory, user_id
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _upload_csv(client: TestClient) -> str:
    content = pd.DataFrame({"sales": [100, 150, 200], "profit": [20, 30, 45]}).to_csv(index=False)
    response = client.post(
        "/api/v1/datasets",
        files={"file": ("sales.csv", content.encode(), "text/csv")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def _upload_xlsx(client: TestClient) -> str:
    content = BytesIO()
    pd.DataFrame({"units": [4, 8, 12], "returns": [0, 1, 0]}).to_excel(
        content,
        index=False,
        engine="openpyxl",
    )
    response = client.post(
        "/api/v1/datasets",
        files={"file": ("orders.xlsx", content.getvalue(), "application/octet-stream")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def _configure_graph(monkeypatch, *, checkpointer=None):
    captured: list[pd.DataFrame] = []

    async def analyse_dataset(*, df, **_kwargs):
        captured.append(df.copy())
        return {"summary": f"Analysed {len(df)} rows."}

    orchestrator_llm = SimpleNamespace(
        generate_text=AsyncMock(return_value=json.dumps({
            "task_type": "data_analysis",
            "execution_plan": ["analytics"],
            "reason": "Analyze the selected dataset.",
        }))
    )
    monkeypatch.setattr("app.agentic.nodes.orchestrator.get_llm_service", lambda: orchestrator_llm)
    monkeypatch.setattr(
        "app.agentic.nodes.analytics_node.AnalyticsAgent",
        lambda: SimpleNamespace(analyse_dataset=analyse_dataset),
    )
    monkeypatch.setattr(
        "app.agentic.nodes.reporting_node.ReportingAgent",
        lambda: SimpleNamespace(generate_report=AsyncMock(return_value={
            "report_status": "success",
            "report": "Analysis report based on supplied dataset.",
        })),
    )
    response_llm = SimpleNamespace(
        generate_structured_json=AsyncMock(return_value=json.dumps({
            "answer": "The selected dataset was analysed.",
        }))
    )
    monkeypatch.setattr(
        "app.agentic.nodes.response_node.get_llm_service",
        lambda: response_llm,
    )
    graph = build_axis_graph(checkpointer=checkpointer)
    monkeypatch.setattr(chat_route, "build_axis_graph", lambda: graph)
    return captured, graph


@pytest.mark.parametrize(
    ("uploader", "columns"),
    [(_upload_csv, ["sales", "profit"]), (_upload_xlsx, ["units", "returns"])],
)
def test_chat_resolves_and_analyses_existing_owned_csv_and_xlsx(
    chat_dataset_api,
    monkeypatch,
    uploader,
    columns,
):
    client, session_factory, _user_id = chat_dataset_api
    dataset_id = uploader(client)
    captured, _graph = _configure_graph(monkeypatch)
    monkeypatch.setattr("app.core.config.settings.MEMORY_EXTRACTION_ENABLED", False)

    response = client.post(
        "/api/v1/chat",
        json={"message": "Analyse this dataset", "dataset_id": dataset_id},
    )

    assert response.status_code == 200
    assert response.json()["response"] == "The selected dataset was analysed."
    assert len(captured) == 1
    assert list(captured[0].columns) == columns
    with session_factory() as db:
        workflow = db.scalar(
            select(WorkflowExecution).where(
                WorkflowExecution.workflow_id == response.json()["workflow_id"]
            )
        )
        assert workflow is not None
        assert workflow.original_input["dataset_id"] == dataset_id


def test_chat_rejects_cross_user_dataset_before_creating_workflow(chat_dataset_api):
    client, session_factory, user_id = chat_dataset_api
    dataset_id = _upload_csv(client)
    user_id["value"] = "dataset-chat-other"

    response = client.post(
        "/api/v1/chat",
        json={"message": "Analyse it", "dataset_id": dataset_id},
    )

    assert response.status_code == 404
    with session_factory() as db:
        assert db.scalars(select(WorkflowExecution)).all() == []


def test_chat_returns_not_found_for_missing_or_deleted_dataset(chat_dataset_api):
    client, _session_factory, _user_id = chat_dataset_api
    missing = client.post(
        "/api/v1/chat",
        json={"message": "Analyse it", "dataset_id": "missing-dataset"},
    )
    assert missing.status_code == 404

    dataset_id = _upload_csv(client)
    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 200
    deleted = client.post(
        "/api/v1/chat",
        json={"message": "Analyse it", "dataset_id": dataset_id},
    )
    assert deleted.status_code == 404


def test_chat_without_dataset_keeps_existing_request_behavior(chat_dataset_api, monkeypatch):
    client, _session_factory, _user_id = chat_dataset_api
    _captured, _graph = _configure_graph(monkeypatch)
    monkeypatch.setattr("app.core.config.settings.MEMORY_EXTRACTION_ENABLED", False)

    response = client.post("/api/v1/chat", json={"message": "Hello AXIS"})

    assert response.status_code == 200
    assert response.json()["response"] == "The selected dataset was analysed."


@pytest.mark.asyncio
async def test_managed_dataset_checkpoint_state_is_serializable(
    chat_dataset_api,
    monkeypatch,
):
    client, _session_factory, _user_id = chat_dataset_api
    dataset_id = _upload_csv(client)
    captured, graph = _configure_graph(
        monkeypatch,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "dataset-checkpoint-thread"}}

    result = await graph.ainvoke(
        {
            "user_request": "Analyse the selected dataset",
            "user_id": "dataset-chat-owner",
            "dataset_id": dataset_id,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        },
        config=config,
    )
    snapshot = await graph.aget_state(config)

    assert len(captured) == 1
    assert result["analytics_result"]["summary"] == "Analysed 3 rows."
    assert snapshot.values["original_df"] is None
    assert snapshot.values["processed_df"] is None
    assert "trained_model" not in snapshot.values
    serializer = JsonPlusSerializer()
    assert serializer.dumps_typed(snapshot.values)[0]


@pytest.mark.asyncio
async def test_managed_dataset_state_round_trips_through_postgres_checkpointer(
    chat_dataset_api,
    monkeypatch,
):
    """Exercise the configured PostgresSaver across a pool restart."""

    client, _session_factory, _user_id = chat_dataset_api
    dataset_id = _upload_csv(client)
    thread_id = f"dataset-checkpoint-{uuid4()}"
    config = {"configurable": {"thread_id": thread_id}}

    pool1, saver1 = create_postgres_checkpointer()
    try:
        _captured, graph1 = _configure_graph(monkeypatch, checkpointer=saver1)
        result = await graph1.ainvoke(
            {
                "user_request": "Analyse the selected dataset",
                "user_id": "dataset-chat-owner",
                "dataset_id": dataset_id,
                "tool_results": [],
                "execution_trace": [],
                "errors": [],
            },
            config=config,
        )
        assert result["final_response"] == "The selected dataset was analysed."
    except Exception:
        saver1.delete_thread(thread_id)
        raise
    finally:
        pool1.close()

    pool2, saver2 = create_postgres_checkpointer()
    try:
        _captured, graph2 = _configure_graph(monkeypatch, checkpointer=saver2)
        snapshot = await graph2.aget_state(config)
        restored = snapshot.values

        assert restored["dataset_id"] == dataset_id
        assert restored["user_id"] == "dataset-chat-owner"
        assert restored["dataset_metadata"]["dataset_id"] == dataset_id
        assert restored["dataset_metadata"]["rows"] == 3
        assert restored["dataset_metadata"]["columns"] == ["sales", "profit"]
        assert restored["original_df"] is None
        assert restored["processed_df"] is None
        assert "trained_model" not in restored
        assert not _contains_dataframe_or_estimator(restored)

        dataframe = dataset_context.dataframe_for_node(restored)
        assert dataframe is not None
        assert list(dataframe.columns) == ["sales", "profit"]
        assert len(dataframe) == 3
    finally:
        saver2.delete_thread(thread_id)
        pool2.close()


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
