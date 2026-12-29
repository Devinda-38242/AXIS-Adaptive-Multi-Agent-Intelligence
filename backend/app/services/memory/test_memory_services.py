
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.services.memory import (
    ConversationService,
    MessageService,
    MemoryService,
)


@pytest.fixture
def db_session():
    """Provide an isolated in-memory database for each test."""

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


@pytest.fixture
def services():
    return (
        ConversationService(),
        MessageService(),
        MemoryService(),
    )


def test_create_and_retrieve_conversation(db_session, services):
    conversation_service, _, _ = services

    conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-001",
        title="Test Conversation",
    )

    retrieved = conversation_service.get_conversation(
        db=db_session,
        session_id="session-001",
    )

    assert retrieved is not None
    assert retrieved.id == conversation.id
    assert retrieved.title == "Test Conversation"


def test_get_or_create_conversation(db_session, services):
    conversation_service, _, _ = services

    first = conversation_service.get_or_create_conversation(
        db=db_session,
        session_id="session-002",
    )

    second = conversation_service.get_or_create_conversation(
        db=db_session,
        session_id="session-002",
    )

    assert first.id == second.id


def test_update_conversation_title(db_session, services):
    conversation_service, _, _ = services

    conversation_service.create_conversation(
        db=db_session,
        session_id="session-003",
    )

    updated = conversation_service.update_conversation_title(
        db=db_session,
        session_id="session-003",
        title="Updated Title",
    )

    assert updated is not None
    assert updated.title == "Updated Title"


def test_save_and_retrieve_messages(db_session, services):
    conversation_service, message_service, _ = services

    conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-004",
    )

    message_service.save_message(
        db=db_session,
        conversation_id=conversation.id,
        role="user",
        content="Hello AXIS",
    )

    message_service.save_message(
        db=db_session,
        conversation_id=conversation.id,
        role="assistant",
        content="Hello! How can I help?",
    )

    messages = message_service.get_conversation_messages(
        db=db_session,
        conversation_id=conversation.id,
    )

    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[1].role == "assistant"


def test_get_recent_messages(db_session, services):
    conversation_service, message_service, _ = services

    conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-005",
    )

    for index in range(5):
        message_service.save_message(
            db=db_session,
            conversation_id=conversation.id,
            role="user",
            content=f"Message {index}",
        )

    messages = message_service.get_recent_messages(
        db=db_session,
        conversation_id=conversation.id,
        limit=2,
    )

    assert len(messages) == 2
    assert messages[0].content == "Message 3"
    assert messages[1].content == "Message 4"


def test_save_and_retrieve_memories(db_session, services):
    conversation_service, _, memory_service = services

    conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-006",
    )

    memory_service.save_memory(
        db=db_session,
        user_id="user-001",
        session_id="session-006",
        conversation_id=conversation.id,
        content="User prefers detailed explanations.",
        memory_type="preference",
    )

    memory_service.save_memory(
        db=db_session,
        user_id="user-001",
        content="AXIS uses Gemini.",
        memory_type="fact",
    )

    memories = memory_service.get_memories(
        db=db_session,
        user_id="user-001",
    )

    preferences = memory_service.get_memories(
        db=db_session,
        user_id="user-001",
        memory_type="preference",
    )

    assert len(memories) == 2
    assert len(preferences) == 1
    assert preferences[0].memory_type == "preference"


def test_memories_can_be_retrieved_across_sessions(db_session, services):
    conversation_service, _, memory_service = services

    first_conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-A",
    )

    second_conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-B",
    )

    memory_service.save_memory(
        db=db_session,
        user_id="user-001",
        session_id="session-A",
        conversation_id=first_conversation.id,
        content="User prefers detailed explanations.",
        memory_type="preference",
    )

    memory_service.save_memory(
        db=db_session,
        user_id="user-001",
        session_id="session-B",
        conversation_id=second_conversation.id,
        content="User works on AXIS.",
        memory_type="context",
    )

    memories = memory_service.get_memories(
        db=db_session,
        user_id="user-001",
    )

    assert len(memories) == 2
    assert {memory.session_id for memory in memories} == {
        "session-A",
        "session-B",
    }


def test_memories_are_isolated_by_user(db_session, services):
    _, _, memory_service = services

    memory_service.save_memory(
        db=db_session,
        user_id="user-A",
        content="Memory belonging to user A.",
    )

    memory_service.save_memory(
        db=db_session,
        user_id="user-B",
        content="Memory belonging to user B.",
    )

    memories_a = memory_service.get_memories(
        db=db_session,
        user_id="user-A",
    )

    memories_b = memory_service.get_memories(
        db=db_session,
        user_id="user-B",
    )

    assert len(memories_a) == 1
    assert len(memories_b) == 1
    assert memories_a[0].content != memories_b[0].content


def test_update_and_delete_memory(db_session, services):
    _, _, memory_service = services

    memory = memory_service.save_memory(
        db=db_session,
        user_id="user-007",
        content="Original memory.",
    )

    updated = memory_service.update_memory(
        db=db_session,
        memory_id=memory.id,
        user_id="user-007",
        content="Updated memory.",
    )

    assert updated is not None
    assert updated.content == "Updated memory."

    deleted = memory_service.delete_memory(
        db=db_session,
        memory_id=memory.id,
        user_id="user-007",
    )

    assert deleted is True

    remaining = memory_service.get_memories(
        db=db_session,
        user_id="user-007",
    )

    assert remaining == []


def test_user_cannot_update_another_users_memory(db_session, services):
    _, _, memory_service = services

    memory = memory_service.save_memory(
        db=db_session,
        user_id="owner-user",
        content="Private memory.",
    )

    updated = memory_service.update_memory(
        db=db_session,
        memory_id=memory.id,
        user_id="different-user",
        content="Unauthorized update.",
    )

    assert updated is None


def test_user_cannot_delete_another_users_memory(db_session, services):
    _, _, memory_service = services

    memory = memory_service.save_memory(
        db=db_session,
        user_id="owner-user",
        content="Private memory.",
    )

    deleted = memory_service.delete_memory(
        db=db_session,
        memory_id=memory.id,
        user_id="different-user",
    )

    assert deleted is False


def test_reject_invalid_message_role(db_session, services):
    conversation_service, message_service, _ = services

    conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-008",
    )

    with pytest.raises(ValueError):
        message_service.save_message(
            db=db_session,
            conversation_id=conversation.id,
            role="invalid",
            content="Test message",
        )


def test_reject_empty_memory(db_session, services):
    _, _, memory_service = services

    with pytest.raises(ValueError):
        memory_service.save_memory(
            db=db_session,
            user_id="user-009",
            content="   ",
        )


def test_memory_cannot_reference_another_sessions_conversation(
    db_session,
    services,
):
    conversation_service, _, memory_service = services

    conversation = conversation_service.create_conversation(
        db=db_session,
        session_id="session-owner",
    )

    with pytest.raises(ValueError, match="does not belong"):
        memory_service.save_memory(
            db=db_session,
            user_id="user-010",
            session_id="different-session",
            conversation_id=conversation.id,
            content="This should not be saved.",
        )
