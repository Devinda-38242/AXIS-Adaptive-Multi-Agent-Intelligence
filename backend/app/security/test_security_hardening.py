import importlib
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agentic.nodes.dataset_ingestion_node import dataset_ingestion_node
from app.agentic.tools.data_ingestion_tools import load_dataset
from app.agentic.tools.document_ingestion_tools import extract_document_text
from app.api.routes import chat as chat_route
from app.core.config import Settings, settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.services.memory import (
    ConversationOwnershipError,
    ConversationService,
    MessageService,
)
from app.services.workflow import WorkflowService


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def api_env():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = TestClient(app)
    csrf = client.get("/api/v1/auth/csrf").json()["csrf_token"]
    registration = client.post(
        "/api/v1/auth/register",
        headers={"X-CSRF-Token": csrf},
        json={"full_name": "Security Test", "email": "security-test@example.com", "password": "correct horse battery staple 42"},
    )
    assert registration.status_code == 201
    client.headers.update({"X-CSRF-Token": csrf})
    try:
        yield client, session_factory, registration.json()["id"]
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_conversation_owner_access_and_reassignment_rejection(db_session):
    service = ConversationService()
    created = service.create_conversation(
        db_session,
        session_id="owned-session",
        user_id="owner-1",
    )

    retrieved = service.get_conversation(
        db_session,
        session_id="owned-session",
        user_id="owner-1",
    )
    assert retrieved.id == created.id
    assert retrieved.user_id == "owner-1"

    with pytest.raises(ConversationOwnershipError):
        service.get_conversation(
            db_session,
            session_id="owned-session",
            user_id="owner-2",
        )

    with pytest.raises(ConversationOwnershipError):
        service.get_or_create_conversation(
            db_session,
            session_id="owned-session",
            user_id="owner-2",
        )

    assert (
        service.get_conversation(
            db_session,
            "owned-session",
            user_id="owner-1",
        ).user_id
        == "owner-1"
    )

    legacy = service.create_conversation(
        db_session,
        session_id="ownerless-legacy-session",
    )
    with pytest.raises(ConversationOwnershipError):
        service.get_or_create_conversation(
            db_session,
            session_id="ownerless-legacy-session",
            user_id="first-client-to-claim",
        )
    assert legacy.user_id is None


def test_duplicate_session_creation_recovers_for_same_owner(db_session, monkeypatch):
    service = ConversationService()
    original_create = service.create_conversation
    first_call = True

    def create_after_race(*args, **kwargs):
        nonlocal first_call
        if first_call:
            first_call = False
            original_create(*args, **kwargs)
            raise IntegrityError("duplicate session", {}, Exception())
        return original_create(*args, **kwargs)

    monkeypatch.setattr(service, "create_conversation", create_after_race)
    created = service.get_or_create_conversation(
        db_session,
        session_id="race-session",
        user_id="owner",
    )
    assert created.user_id == "owner"
    assert service.get_conversation(db_session, "race-session", "owner").id == created.id


def test_legacy_conversation_migration_preserves_rows_without_owner():
    migration = importlib.import_module(
        "migrations.versions.bd71c8a4e209_add_conversation_ownership"
    )
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE conversations ("
                "id VARCHAR(36) PRIMARY KEY, session_id VARCHAR(100) NOT NULL, "
                "title VARCHAR(255), created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO conversations VALUES "
                "('legacy-id', 'legacy-session', 'Legacy', "
                "'2026-01-01', '2026-01-01')"
            )
        )
        context = MigrationContext.configure(connection)
        with Operations.context(context):
            migration.upgrade()

        row = connection.execute(
            text("SELECT id, session_id, user_id FROM conversations")
        ).one()
        assert row == ("legacy-id", "legacy-session", None)
        assert "ix_conversations_user_id" in {
            index["name"] for index in inspect(connection).get_indexes("conversations")
        }

        with Operations.context(context):
            migration.downgrade()
        assert connection.execute(
            text("SELECT id, session_id FROM conversations")
        ).one() == ("legacy-id", "legacy-session")
    engine.dispose()


def test_chat_rejects_reuse_by_different_client_user(api_env, monkeypatch):
    client, session_factory, owner_id = api_env
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"final_response": "Initial response"})
    with patch.object(chat_route, "build_axis_graph", return_value=graph):
        initial = client.post(
            "/api/v1/chat",
            json={
                "session_id": "chat-session",
                "message": "Keep this private.",
            },
        )
        assert initial.status_code == 200
        other = TestClient(app)
        other_csrf = other.get("/api/v1/auth/csrf").json()["csrf_token"]
        other.post("/api/v1/auth/register", headers={"X-CSRF-Token": other_csrf}, json={"full_name": "Other", "email": "security-other@example.com", "password": "correct horse battery staple 42"})
        other.headers.update({"X-CSRF-Token": other_csrf})
        refused = other.post(
            "/api/v1/chat",
            json={
                "session_id": "chat-session",
                "message": "Try to reuse it.",
            },
        )

    assert refused.status_code == 404
    assert refused.json()["detail"] == "Conversation not found."
    assert graph.ainvoke.await_count == 1
    with session_factory() as db:
        conversation = ConversationService().get_conversation(
            db,
            session_id="chat-session",
            user_id=owner_id,
        )
        messages = MessageService().get_conversation_messages(db, conversation.id)
        assert [message.content for message in messages] == [
            "Keep this private.",
            "Initial response",
        ]


def test_chat_api_redacts_internal_exceptions(api_env, monkeypatch, caplog):
    client, _, _ = api_env
    secret_error = "private /srv/axis/data.csv bearer-top-secret"
    monkeypatch.setattr(
        chat_route.conversation_service,
        "get_or_create_conversation",
        MagicMock(side_effect=RuntimeError(secret_error)),
    )

    with caplog.at_level(logging.ERROR):
        response = client.post(
            "/api/v1/chat",
            json={"message": "hello"},
        )

    assert response.status_code == 503
    assert secret_error not in response.text
    assert secret_error not in caplog.text


def test_workflow_ownership_and_sensitive_history_are_redacted(api_env):
    client, session_factory, owner_id = api_env
    service = WorkflowService()
    with session_factory() as db:
        workflow = service.create_workflow(db, user_id=owner_id)
        workflow.last_error = "password=not-for-api /private/path"
        workflow.last_error_type = "RuntimeError"
        workflow.execution_history = [
            *workflow.execution_history,
            {"event": "old_failure", "detail": "api_key=never-return"},
        ]
        db.commit()
        workflow_id = workflow.workflow_id

    other = TestClient(app)
    other_csrf = other.get("/api/v1/auth/csrf").json()["csrf_token"]
    other.post("/api/v1/auth/register", headers={"X-CSRF-Token": other_csrf}, json={"full_name": "Other", "email": "security-workflow-other@example.com", "password": "correct horse battery staple 42"})
    denied = other.get(
        f"/api/v1/workflows/{workflow_id}",
    )
    assert denied.status_code == 403

    response = client.get(
        f"/api/v1/workflows/{workflow_id}",
    )
    assert response.status_code == 200
    body = response.json()
    assert body["last_error"] == (
        "Workflow execution failed; see last_error_type for diagnostics."
    )
    assert "detail" not in body["execution_history"][-1]
    assert "never-return" not in response.text
    assert "/private/path" not in response.text


def test_nested_sensitive_workflow_input_is_removed(db_session):
    service = WorkflowService()
    workflow = service.create_workflow(
        db_session,
        user_id="client",
        original_input={
            "user_request": "resume-relevant text",
            "nested": [
                {
                    "Authorization": "Bearer do-not-store",
                    "Api-Key": "do-not-store-either",
                    "db_password": "not-retained",
                    "safe": "retained",
                }
            ],
        },
    )
    assert workflow.original_input == {
        "user_request": "resume-relevant text",
        "nested": [{"safe": "retained"}],
    }


def test_ingestion_limits_and_safe_metadata(tmp_path, monkeypatch):
    dataset = tmp_path / "oversized.csv"
    dataset.write_text("column\n12345\n", encoding="utf-8")
    monkeypatch.setattr(settings, "DATASET_MAX_FILE_SIZE_BYTES", 4)
    with pytest.raises(ValueError, match="maximum allowed file size"):
        load_dataset(str(dataset))

    document = tmp_path / "oversized.txt"
    document.write_text("large enough", encoding="utf-8")
    monkeypatch.setattr(settings, "DOCUMENT_MAX_FILE_SIZE_BYTES", 4)
    with pytest.raises(ValueError, match="maximum allowed file size"):
        extract_document_text(str(document))

    monkeypatch.setattr(settings, "DATASET_MAX_FILE_SIZE_BYTES", 1024 * 1024)
    valid_dataset = tmp_path / "normal.csv"
    pd.DataFrame({"value": [1]}).to_csv(valid_dataset, index=False)
    _, metadata = load_dataset(str(valid_dataset))
    assert metadata["file_path"] == valid_dataset.name
    assert str(tmp_path) not in str(metadata)

    monkeypatch.setattr(settings, "DOCUMENT_MAX_FILE_SIZE_BYTES", 1024 * 1024)
    valid_document = tmp_path / "normal.txt"
    valid_document.write_text("safe text", encoding="utf-8")
    document_metadata = extract_document_text(str(valid_document))
    assert document_metadata["file_path"] == valid_document.name
    assert str(tmp_path) not in str(document_metadata)


@pytest.mark.parametrize(
    ("parser", "extension", "contents"),
    [
        (load_dataset, ".csv", b'a,b\n"unterminated,2\n'),
        (load_dataset, ".xlsx", b"not an xlsx archive"),
        (extract_document_text, ".pdf", b"not a pdf document"),
        (extract_document_text, ".docx", b"not a docx archive"),
    ],
)
def test_malformed_ingestion_is_redacted(tmp_path, parser, extension, contents):
    source = tmp_path / f"malformed{extension}"
    source.write_bytes(contents)
    with pytest.raises(ValueError) as error:
        parser(str(source))
    assert str(tmp_path) not in str(error.value)


def test_ingestion_rejects_missing_directories_and_unsupported_formats(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(str(tmp_path / "missing.csv"))
    with pytest.raises(ValueError, match="regular file"):
        load_dataset(str(tmp_path))

    unsupported_dataset = tmp_path / "unsupported.json"
    unsupported_dataset.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(str(unsupported_dataset))

    unsupported_document = tmp_path / "unsupported.csv"
    unsupported_document.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported document format"):
        extract_document_text(str(unsupported_document))


@pytest.mark.asyncio
async def test_dataset_node_does_not_store_absolute_paths_or_parser_details(
    tmp_path,
    caplog,
):
    source = tmp_path / "missing.csv"
    with caplog.at_level(logging.WARNING):
        result = await dataset_ingestion_node(
            {"dataset_reference": str(source), "errors": [], "tool_results": []}
        )

    assert str(tmp_path) not in str(result)
    assert "not found" not in str(result)
    assert "error_type=FileNotFoundError" in caplog.text


def test_configuration_defaults_bounds_overrides_and_production_credentials(
    monkeypatch,
):
    default_settings = Settings(_env_file=None)
    assert default_settings.DEBUG is False
    assert default_settings.DATASET_MAX_FILE_SIZE_BYTES == 25 * 1024 * 1024
    assert default_settings.DOCUMENT_MAX_FILE_SIZE_BYTES == 10 * 1024 * 1024

    monkeypatch.setenv("DATASET_MAX_FILE_SIZE_BYTES", str(2 * 1024 * 1024))
    assert Settings(_env_file=None).DATASET_MAX_FILE_SIZE_BYTES == 2 * 1024 * 1024

    with pytest.raises(ValueError):
        Settings(_env_file=None, DOCUMENT_MAX_FILE_SIZE_BYTES=512)
    with pytest.raises(ValueError):
        Settings(
            _env_file=None,
            DATASET_MAX_FILE_SIZE_BYTES=101 * 1024 * 1024,
        )
    with pytest.raises(ValueError, match="DATABASE_URL"):
        Settings(
            _env_file=None,
            ENVIRONMENT="production",
            DATABASE_URL=default_settings.DATABASE_URL,
        )
