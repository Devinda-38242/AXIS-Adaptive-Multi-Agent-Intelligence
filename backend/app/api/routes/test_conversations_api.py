from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import Conversation, Memory, Message, User, WorkflowExecution
from app.db.session import get_db
from app.main import app
from app.security.auth import get_current_user, require_csrf
from app.services.memory import ConversationService, MessageService


@pytest.fixture
def conversations_api():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    Base.metadata.create_all(engine)
    with session_factory() as db:
        owner = User(
            id="conversation-owner",
            email="conversation-owner@example.test",
            full_name="Conversation Owner",
            password_hash="unused-test-hash",
        )
        other = User(
            id="conversation-other",
            email="conversation-other@example.test",
            full_name="Other User",
            password_hash="unused-test-hash",
        )
        db.add_all([owner, other])
        db.commit()

    current_user_id = {"value": "conversation-owner"}

    def override_db():
        with session_factory() as db:
            yield db

    def override_user():
        with session_factory() as db:
            return db.get(User, current_user_id["value"])

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user] = override_user
    client = TestClient(app)
    app.dependency_overrides[require_csrf] = lambda: None
    try:
        yield client, session_factory, current_user_id
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def _create_conversation(session_factory, user_id: str) -> str:
    with session_factory() as db:
        conversation = ConversationService().create_conversation(
            db,
            session_id=f"session-{uuid4()}",
            user_id=user_id,
        )
        MessageService().save_message(
            db,
            conversation_id=conversation.id,
            role="user",
            content="Persisted message",
        )
        db.add(
            Memory(
                user_id=user_id,
                session_id=conversation.session_id,
                conversation_id=conversation.id,
                content="A durable user preference",
                memory_type="preference",
            )
        )
        db.add(
            WorkflowExecution(
                workflow_id=str(uuid4()),
                thread_id=f"thread-{uuid4()}",
                user_id=user_id,
                session_id=conversation.session_id,
                conversation_id=conversation.id,
            )
        )
        db.commit()
        return conversation.id


def test_owner_deletes_conversation_messages_and_detaches_memory(conversations_api):
    client, session_factory, _current_user = conversations_api
    conversation_id = _create_conversation(session_factory, "conversation-owner")

    response = client.delete(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 204
    with session_factory() as db:
        assert db.get(Conversation, conversation_id) is None
        assert db.scalars(
            select(Message).where(Message.conversation_id == conversation_id)
        ).all() == []
        memory = db.scalar(
            select(Memory).where(Memory.user_id == "conversation-owner")
        )
        assert memory is not None
        assert memory.conversation_id is None
        workflow = db.scalar(
            select(WorkflowExecution).where(
                WorkflowExecution.conversation_id == conversation_id
            )
        )
        assert workflow is not None


def test_deletion_is_persistent_after_session_reopen(conversations_api):
    client, session_factory, _current_user = conversations_api
    conversation_id = _create_conversation(session_factory, "conversation-owner")

    assert client.delete(f"/api/v1/conversations/{conversation_id}").status_code == 204

    # A separate SQLAlchemy session observes the committed deletion.
    with session_factory() as reopened_session:
        assert reopened_session.get(Conversation, conversation_id) is None


def test_other_account_cannot_delete_conversation(conversations_api):
    client, session_factory, current_user_id = conversations_api
    conversation_id = _create_conversation(session_factory, "conversation-owner")
    current_user_id["value"] = "conversation-other"

    response = client.delete(f"/api/v1/conversations/{conversation_id}")

    assert response.status_code == 404
    with session_factory() as db:
        assert db.get(Conversation, conversation_id) is not None


def test_nonexistent_conversation_returns_not_found(conversations_api):
    client, _session_factory, _current_user = conversations_api

    response = client.delete("/api/v1/conversations/does-not-exist")

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."


def test_delete_requires_authentication_and_csrf(conversations_api):
    client, session_factory, _current_user_id = conversations_api
    conversation_id = _create_conversation(session_factory, "conversation-owner")
    app.dependency_overrides.pop(require_csrf)
    app.dependency_overrides.pop(get_current_user)
    client.cookies.clear()

    csrf_token = client.get("/api/v1/auth/csrf").json()["csrf_token"]
    missing_session = client.delete(
        f"/api/v1/conversations/{conversation_id}",
        headers={"X-CSRF-Token": csrf_token},
    )
    assert missing_session.status_code == 401

    # Restore a test-only authenticated principal to isolate CSRF enforcement.
    app.dependency_overrides[get_current_user] = lambda: User(
        id="conversation-owner",
        email="conversation-owner@example.test",
        full_name="Conversation Owner",
        password_hash="unused-test-hash",
    )
    missing_csrf = client.delete(f"/api/v1/conversations/{conversation_id}")
    assert missing_csrf.status_code == 403

