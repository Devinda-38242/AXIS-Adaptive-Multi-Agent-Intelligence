import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import chat as chat_route
from app.core.config import settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.services.memory import (
    ConversationService,
    MemoryExtractionService,
    MemoryService,
    MessageService,
)


@pytest.fixture
def test_env():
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
    registration = client.post(
        "/api/v1/auth/register",
        headers={"X-CSRF-Token": csrf},
        json={"full_name": "Test User", "email": "chat-test@example.com", "password": "correct horse battery staple 42"},
    )
    assert registration.status_code == 201
    owner_id = registration.json()["id"]
    client.headers.update({"X-CSRF-Token": csrf})

    try:
        yield client, TestingSessionLocal, owner_id
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _mock_graph(reply: str = "Assistant reply"):
    captured_states: list[dict] = []

    async def fake_ainvoke(state):
        captured_states.append(state)
        return {"final_response": reply}

    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=fake_ainvoke)
    return graph, captured_states


def test_chat_automatically_extracts_and_persists_memories_across_sessions(
    test_env,
    monkeypatch,
):
    client, SessionLocal, owner_id = test_env
    graph, captured_states = _mock_graph("Sure, I will use FastAPI examples.")

    llm = MagicMock()
    llm.generate_structured_json = AsyncMock(
        side_effect=[
            json.dumps(
                {
                    "candidates": [
                        {
                            "content": "User builds backend services with FastAPI.",
                            "memory_type": "context",
                            "confidence": 0.93,
                            "importance": 0.85,
                            "reason": "Long-term technical context.",
                        }
                    ]
                }
            ),
            json.dumps({"candidates": []}),
        ]
    )

    monkeypatch.setattr(
        chat_route,
        "memory_extraction_service",
        MemoryExtractionService(
            memory_service=chat_route.memory_service,
            llm_service=llm,
        ),
    )

    with patch.object(chat_route, "build_axis_graph", return_value=graph):
        resp_1 = client.post(
            "/api/v1/chat",
            json={
                "session_id": "session-1",
                "message": "I build backend services with FastAPI.",
            },
        )
        assert resp_1.status_code == 200
        assert resp_1.json()["response"] == "Sure, I will use FastAPI examples."

        # Verify stored memory has exact user/session/conversation associations.
        with SessionLocal() as db:
            conv = ConversationService().get_conversation(
                db,
                "session-1",
                user_id=owner_id,
            )
            memories = MemoryService().get_memories(db, user_id=owner_id)
            assert len(memories) == 1
            assert memories[0].user_id == owner_id
            assert memories[0].session_id == "session-1"
            assert memories[0].conversation_id == conv.id

        # Second session for the same user must retrieve the memory.
        resp_2 = client.post(
            "/api/v1/chat",
            json={
                "session_id": "session-2",
                "message": "Suggest a testing pattern for my backend.",
            },
        )
        assert resp_2.status_code == 200
        assert len(captured_states[1]["relevant_memories"]) == 1
        assert (
            captured_states[1]["relevant_memories"][0]["content"]
            == "User builds backend services with FastAPI."
        )

        # Different user must NOT see user-cross's memory.
        other_client = TestClient(app)
        csrf_other = other_client.get("/api/v1/auth/csrf").json()["csrf_token"]
        other_client.post("/api/v1/auth/register", headers={"X-CSRF-Token": csrf_other}, json={"full_name": "Other User", "email": "other-chat-test@example.com", "password": "correct horse battery staple 42"})
        other_client.headers.update({"X-CSRF-Token": csrf_other})
        resp_3 = other_client.post(
            "/api/v1/chat",
            json={
                "session_id": "session-3",
                "message": "Hello!",
            },
            headers={"X-CSRF-Token": csrf_other},
        )
        assert resp_3.status_code == 200
        assert captured_states[2]["relevant_memories"] == []


def test_repeated_requests_keep_history_and_persist_both_turns(test_env, monkeypatch):
    client, SessionLocal, owner_id = test_env
    captured_states: list[dict] = []

    async def respond(state):
        captured_states.append(state)
        return {"final_response": f"Answer {len(captured_states)}"}

    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=respond)
    monkeypatch.setattr(settings, "MEMORY_EXTRACTION_ENABLED", False)

    with patch.object(chat_route, "build_axis_graph", return_value=graph):
        first = client.post("/api/v1/chat", json={"session_id": "same-session", "message": "First question"})
        second = client.post("/api/v1/chat", json={"session_id": "same-session", "message": "Follow up"})

    assert first.status_code == second.status_code == 200
    assert first.json()["response"] == "Answer 1"
    assert second.json()["response"] == "Answer 2"
    assert captured_states[1]["conversation_history"] == [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "Answer 1"},
    ]
    with SessionLocal() as db:
        conversation = ConversationService().get_conversation(db, "same-session", user_id=owner_id)
        persisted = MessageService().get_conversation_messages(db, conversation.id)
        assert [message.content for message in persisted] == [
            "First question", "Answer 1", "Follow up", "Answer 2",
        ]


def test_chat_succeeds_when_memory_extraction_fails(test_env, monkeypatch):
    client, SessionLocal, owner_id = test_env
    graph, _ = _mock_graph("Main chat answer preserved.")

    llm = MagicMock()
    llm.generate_structured_json = AsyncMock(
        side_effect=RuntimeError("Gemini temporarily unavailable.")
    )

    monkeypatch.setattr(
        chat_route,
        "memory_extraction_service",
        MemoryExtractionService(
            memory_service=chat_route.memory_service,
            llm_service=llm,
        ),
    )

    with patch.object(chat_route, "build_axis_graph", return_value=graph):
        resp = client.post(
            "/api/v1/chat",
            json={
                "session_id": "session-safe",
                "message": "I prefer concise answers.",
            },
        )

    assert resp.status_code == 200
    assert resp.json()["response"] == "Main chat answer preserved."

    with SessionLocal() as db:
        conv = ConversationService().get_conversation(
            db,
            "session-safe",
            user_id=owner_id,
        )
        messages = MessageService().get_conversation_messages(db, conv.id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[1].content == "Main chat answer preserved."


def test_chat_preserves_response_when_memory_storage_fails(test_env, monkeypatch):
    client, SessionLocal, owner_id = test_env
    graph, _ = _mock_graph("Assistant response survives DB error.")

    llm = MagicMock()
    llm.generate_structured_json = AsyncMock(
        return_value=json.dumps(
            {
                "candidates": [
                    {
                        "content": "User likes structured responses.",
                        "memory_type": "preference",
                        "confidence": 0.95,
                        "importance": 0.90,
                        "reason": "Explicit preference.",
                    }
                ]
            }
        )
    )

    failing_mem_service = MagicMock(spec=MemoryService)
    failing_mem_service.VALID_MEMORY_TYPES = MemoryService.VALID_MEMORY_TYPES
    failing_mem_service.get_memories.return_value = []
    failing_mem_service.save_memory.side_effect = SQLAlchemyError("Simulated DB error")

    monkeypatch.setattr(
        chat_route,
        "memory_extraction_service",
        MemoryExtractionService(
            memory_service=failing_mem_service,
            llm_service=llm,
        ),
    )

    with patch.object(chat_route, "build_axis_graph", return_value=graph):
        resp = client.post(
            "/api/v1/chat",
            json={
                "session_id": "session-db-fail",
                "message": "I like structured responses.",
            },
        )

    assert resp.status_code == 200
    assert resp.json()["response"] == "Assistant response survives DB error."

    with SessionLocal() as db:
        conv = ConversationService().get_conversation(
            db,
            "session-db-fail",
            user_id=owner_id,
        )
        messages = MessageService().get_conversation_messages(db, conv.id)
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[1].content == "Assistant response survives DB error."


def test_chat_skips_extraction_when_disabled(test_env, monkeypatch):
    client, _, _ = test_env
    graph, _ = _mock_graph("Disabled extraction reply.")
    monkeypatch.setattr(settings, "MEMORY_EXTRACTION_ENABLED", False)

    llm = MagicMock()
    llm.generate_structured_json = AsyncMock(return_value='{"candidates": []}')

    monkeypatch.setattr(
        chat_route,
        "memory_extraction_service",
        MemoryExtractionService(
            memory_service=chat_route.memory_service,
            llm_service=llm,
        ),
    )

    with patch.object(chat_route, "build_axis_graph", return_value=graph):
        resp = client.post(
            "/api/v1/chat",
            json={
                "session_id": "session-off",
                "message": "Remember this preference.",
            },
        )

    assert resp.status_code == 200
    assert resp.json()["response"] == "Disabled extraction reply."
    llm.generate_structured_json.assert_not_called()


def test_chat_database_failure_is_logged_by_stage_without_exposing_details(
    test_env,
    monkeypatch,
    caplog,
):
    client, _, _ = test_env
    monkeypatch.setattr(
        chat_route.conversation_service,
        "get_or_create_conversation",
        MagicMock(side_effect=SQLAlchemyError("private database diagnostic")),
    )

    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "session-db-stage",
            "message": "This request must not appear in logs.",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Conversation storage is temporarily unavailable."
    assert "stage=conversation_lookup_or_create" in caplog.text
    assert "error_type=SQLAlchemyError" in caplog.text
    assert "private database diagnostic" not in caplog.text
    assert "This request must not appear in logs." not in caplog.text
