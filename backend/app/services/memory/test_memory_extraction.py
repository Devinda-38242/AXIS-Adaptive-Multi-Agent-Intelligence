import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import errors
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.db.base import Base
from app.schemas.memory_extraction import MemoryAction, MemoryCandidate, MemoryType
from app.services.llm.gemini_service import GeminiService
from app.services.memory import (
    ConversationService,
    MemoryExtractionService,
    MemoryService,
)
from app.services.memory.memory_deduplication import (
    DeduplicationDecisionType,
    compute_similarity,
    evaluate_deduplication,
    normalize_text,
)


@pytest.fixture
def db_session():
    """Provide an isolated in-memory SQLite database for each test."""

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


def _make_llm(response_text: str | Exception) -> MagicMock:
    llm = MagicMock()
    if isinstance(response_text, Exception):
        llm.generate_structured_json = AsyncMock(side_effect=response_text)
    else:
        llm.generate_structured_json = AsyncMock(return_value=response_text)
    return llm


@pytest.mark.asyncio
async def test_successful_extraction_and_storage(db_session):
    conv = ConversationService().create_conversation(
        db=db_session,
        session_id="sess-1",
    )
    payload = {
        "candidates": [
            {
                "content": "User prefers concise bullet-point technical summaries.",
                "memory_type": "preference",
                "confidence": 0.92,
                "importance": 0.85,
                "reason": "Explicit formatting preference useful across sessions.",
            },
            {
                "content": "AXIS backend uses FastAPI and PostgreSQL.",
                "memory_type": "fact",
                "confidence": 0.95,
                "importance": 0.80,
                "reason": "Stable project architecture fact.",
            },
        ]
    }
    memory_service = MemoryService()
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="I prefer concise bullet-point technical summaries. Our backend uses FastAPI and PostgreSQL.",
        assistant_response="Noted! I will keep summaries concise.",
        session_id="sess-1",
        conversation_id=conv.id,
    )

    assert result.status == "success"
    assert result.saved_count == 2
    assert result.updated_count == 0
    assert result.skipped_count == 0

    stored = memory_service.get_memories(db=db_session, user_id="user-1")
    assert len(stored) == 2
    assert {m.memory_type for m in stored} == {"preference", "fact"}
    assert all(m.session_id == "sess-1" for m in stored)
    assert all(m.conversation_id == conv.id for m in stored)


@pytest.mark.asyncio
async def test_no_extractable_memories(db_session):
    memory_service = MemoryService()
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps({"candidates": []})),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="Hello!",
        assistant_response="Hi there! How can I help?",
    )

    assert result.status == "success"
    assert result.saved_count == 0
    assert result.updated_count == 0
    assert memory_service.get_memories(db=db_session, user_id="user-1") == []


@pytest.mark.asyncio
async def test_invalid_gemini_response_fails_safely(db_session):
    memory_service = MemoryService()
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(RuntimeError("Gemini API rate limit reached.")),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="I use Python 3.13.",
        assistant_response="Great choice.",
    )

    assert result.status == "failed"
    assert result.saved_count == 0
    assert "rate limit" in (result.error or "").lower()
    assert memory_service.get_memories(db=db_session, user_id="user-1") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_output",
    [
        "not valid json at all",
        json.dumps(["a", "list"]),
        json.dumps({"wrong_key": []}),
        json.dumps({"candidates": "not-a-list"}),
        "   ",
    ],
)
async def test_malformed_structured_output_fails_safely(db_session, raw_output):
    service = MemoryExtractionService(
        memory_service=MemoryService(),
        llm_service=_make_llm(raw_output),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="Remember my project uses LangGraph.",
        assistant_response="Got it.",
    )

    assert result.status == "failed"
    assert result.saved_count == 0


@pytest.mark.asyncio
async def test_invalid_category_and_empty_content_skipped_while_valid_saved(db_session):
    payload = {
        "candidates": [
            {
                "content": "Valid durable instruction to cite sources.",
                "memory_type": "instruction",
                "confidence": 0.9,
                "importance": 0.9,
                "reason": "Stable user instruction.",
            },
            {
                "content": "Bad category entry.",
                "memory_type": "unsupported_type",
                "confidence": 0.9,
                "importance": 0.9,
                "reason": "Invalid category.",
            },
            {
                "content": "   ",
                "memory_type": "general",
                "confidence": 0.9,
                "importance": 0.9,
                "reason": "Empty content.",
            },
        ]
    }
    memory_service = MemoryService()
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="Always cite sources.",
        assistant_response="Understood.",
    )

    assert result.status == "success"
    assert result.saved_count == 1
    assert result.skipped_count == 2
    assert any(o.action == MemoryAction.SKIPPED_INVALID for o in result.outcomes)
    assert len(memory_service.get_memories(db=db_session, user_id="user-1")) == 1


@pytest.mark.asyncio
async def test_excessively_long_content_rejected(db_session, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_MAX_CONTENT_LENGTH", 80)
    payload = {
        "candidates": [
            {
                "content": "A" * 120,
                "memory_type": "context",
                "confidence": 0.95,
                "importance": 0.95,
                "reason": "Too long to store.",
            }
        ]
    }
    service = MemoryExtractionService(
        memory_service=MemoryService(),
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="Long context",
        assistant_response="Okay.",
    )

    assert result.status == "success"
    assert result.saved_count == 0
    assert result.outcomes[0].action == MemoryAction.SKIPPED_INVALID


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "secret_text",
    [
        "My OpenAI API key is sk-proj-1234567890abcdef1234.",
        "User password: SuperSecretPassword123!",
        "Access token = ghp_1234567890abcdefghij1234567890",
        "User SSN is 123-45-6789.",
        "-----BEGIN RSA PRIVATE KEY-----",
    ],
)
async def test_sensitive_information_rejected(db_session, secret_text):
    payload = {
        "candidates": [
            {
                "content": secret_text,
                "memory_type": "fact",
                "confidence": 0.99,
                "importance": 0.99,
                "reason": "Should be blocked by sensitive filter.",
            }
        ]
    }
    memory_service = MemoryService()
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message=secret_text,
        assistant_response="Please do not share secrets.",
    )

    assert result.status == "success"
    assert result.saved_count == 0
    assert result.outcomes[0].action == MemoryAction.SKIPPED_SENSITIVE
    assert result.outcomes[0].content == "[REDACTED]"
    assert memory_service.get_memories(db=db_session, user_id="user-1") == []


@pytest.mark.asyncio
async def test_confidence_and_importance_thresholds(db_session, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_MIN_CONFIDENCE", 0.75)
    monkeypatch.setattr(settings, "MEMORY_MIN_IMPORTANCE", 0.70)

    payload = {
        "candidates": [
            {
                "content": "Low confidence candidate.",
                "memory_type": "general",
                "confidence": 0.60,
                "importance": 0.90,
                "reason": "Below confidence threshold.",
            },
            {
                "content": "Low importance candidate.",
                "memory_type": "general",
                "confidence": 0.90,
                "importance": 0.50,
                "reason": "Below importance threshold.",
            },
            {
                "content": "User builds AXIS with LangGraph workflows.",
                "memory_type": "context",
                "confidence": 0.85,
                "importance": 0.80,
                "reason": "Meets both thresholds.",
            },
        ]
    }
    service = MemoryExtractionService(
        memory_service=MemoryService(),
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="I build AXIS with LangGraph.",
        assistant_response="Nice architecture.",
    )

    assert result.saved_count == 1
    assert result.skipped_count == 2
    low_score = [
        o for o in result.outcomes if o.action == MemoryAction.SKIPPED_LOW_SCORE
    ]
    assert len(low_score) == 2


@pytest.mark.asyncio
async def test_batch_duplicate_candidates_deduplicated(db_session):
    payload = {
        "candidates": [
            {
                "content": "User prefers concise code reviews.",
                "memory_type": "preference",
                "confidence": 0.9,
                "importance": 0.8,
                "reason": "First occurrence.",
            },
            {
                "content": "user prefers concise code reviews!",
                "memory_type": "preference",
                "confidence": 0.9,
                "importance": 0.8,
                "reason": "Duplicate occurrence in same batch.",
            },
        ]
    }
    service = MemoryExtractionService(
        memory_service=MemoryService(),
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="I like concise code reviews.",
        assistant_response="Understood.",
    )

    assert result.saved_count == 1
    assert result.skipped_count == 1
    assert result.outcomes[1].action == MemoryAction.SKIPPED_DUPLICATE


@pytest.mark.asyncio
async def test_extraction_disabled_skips_llm_call(db_session, monkeypatch):
    monkeypatch.setattr(settings, "MEMORY_EXTRACTION_ENABLED", False)
    llm = _make_llm(json.dumps({"candidates": []}))
    service = MemoryExtractionService(
        memory_service=MemoryService(),
        llm_service=llm,
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-1",
        user_message="I prefer dark mode.",
        assistant_response="Okay.",
    )

    assert result.status == "disabled"
    llm.generate_structured_json.assert_not_called()


def test_deduplication_exact_and_normalized_duplicates(db_session):
    memory_service = MemoryService()
    existing = memory_service.save_memory(
        db=db_session,
        user_id="user-dup",
        content="User prefers PostgreSQL for backend storage.",
        memory_type="preference",
    )

    exact = MemoryCandidate(
        content="User prefers PostgreSQL for backend storage.",
        memory_type=MemoryType.PREFERENCE,
        confidence=0.9,
        importance=0.8,
        reason="Exact match.",
    )
    decision_exact = evaluate_deduplication(exact, [existing])
    assert decision_exact.decision == DeduplicationDecisionType.DUPLICATE

    normalized = MemoryCandidate(
        content="  user prefers postgresql for backend storage!! ",
        memory_type=MemoryType.PREFERENCE,
        confidence=0.9,
        importance=0.8,
        reason="Normalized match.",
    )
    decision_norm = evaluate_deduplication(normalized, [existing])
    assert decision_norm.decision == DeduplicationDecisionType.DUPLICATE
    assert normalize_text(normalized.content) == normalize_text(existing.content)
    assert compute_similarity(normalized.content, existing.content) == 1.0


@pytest.mark.asyncio
async def test_deduplication_explicit_update_updates_existing_memory(db_session):
    memory_service = MemoryService()
    existing = memory_service.save_memory(
        db=db_session,
        user_id="user-upd",
        content="User prefers detailed long explanations.",
        memory_type="preference",
    )

    payload = {
        "candidates": [
            {
                "content": "User now prefers brief bullet-point explanations.",
                "memory_type": "preference",
                "confidence": 0.92,
                "importance": 0.85,
                "reason": "User explicitly changed formatting preference.",
                "action_hint": "update",
                "updates_existing_content": "User prefers detailed long explanations.",
            }
        ]
    }
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-upd",
        user_message="Actually, going forward I prefer brief bullet-point explanations instead of detailed long ones.",
        assistant_response="Updated your preference.",
    )

    assert result.status == "success"
    assert result.saved_count == 0
    assert result.updated_count == 1
    assert result.outcomes[0].memory_id == existing.id

    stored = memory_service.get_memories(db=db_session, user_id="user-upd")
    assert len(stored) == 1
    assert stored[0].id == existing.id
    assert stored[0].content == "User now prefers brief bullet-point explanations."


@pytest.mark.asyncio
async def test_deduplication_conflicting_info_retains_existing_memory(db_session):
    memory_service = MemoryService()
    existing = memory_service.save_memory(
        db=db_session,
        user_id="user-conf",
        content="User prefers PostgreSQL for backend storage.",
        memory_type="preference",
    )

    payload = {
        "candidates": [
            {
                "content": "User does not prefer PostgreSQL for backend storage.",
                "memory_type": "preference",
                "confidence": 0.78,
                "importance": 0.80,
                "reason": "Conflicting statement without explicit update confirmation.",
                "action_hint": "new",
            }
        ]
    }
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-conf",
        user_message="Maybe not PostgreSQL.",
        assistant_response="We can discuss tradeoffs.",
    )

    assert result.status == "success"
    assert result.saved_count == 0
    assert result.updated_count == 0
    assert result.outcomes[0].action == MemoryAction.SKIPPED_CONFLICT

    stored = memory_service.get_memories(db=db_session, user_id="user-conf")
    assert len(stored) == 1
    assert stored[0].id == existing.id
    assert stored[0].content == "User prefers PostgreSQL for backend storage."


@pytest.mark.asyncio
async def test_deduplication_enforces_user_ownership(db_session):
    memory_service = MemoryService()
    memory_service.save_memory(
        db=db_session,
        user_id="user-A",
        content="User uses Python 3.13 and FastAPI.",
        memory_type="fact",
    )

    payload = {
        "candidates": [
            {
                "content": "User uses Python 3.13 and FastAPI.",
                "memory_type": "fact",
                "confidence": 0.95,
                "importance": 0.85,
                "reason": "Stated by user B independently.",
            }
        ]
    }
    service = MemoryExtractionService(
        memory_service=memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result_b = await service.extract_and_store(
        db=db_session,
        user_id="user-B",
        user_message="I use Python 3.13 and FastAPI.",
        assistant_response="Noted.",
    )

    assert result_b.saved_count == 1
    assert len(memory_service.get_memories(db=db_session, user_id="user-A")) == 1
    assert len(memory_service.get_memories(db=db_session, user_id="user-B")) == 1


@pytest.mark.asyncio
async def test_storage_failure_rolls_back_without_raising(db_session):
    payload = {
        "candidates": [
            {
                "content": "User prefers pytest for automated testing.",
                "memory_type": "preference",
                "confidence": 0.95,
                "importance": 0.85,
                "reason": "Clear tooling preference.",
            }
        ]
    }
    failing_memory_service = MagicMock(spec=MemoryService)
    failing_memory_service.VALID_MEMORY_TYPES = MemoryService.VALID_MEMORY_TYPES
    failing_memory_service.get_memories.return_value = []
    failing_memory_service.save_memory.side_effect = SQLAlchemyError("DB write error")

    service = MemoryExtractionService(
        memory_service=failing_memory_service,
        llm_service=_make_llm(json.dumps(payload)),
    )

    result = await service.extract_and_store(
        db=db_session,
        user_id="user-err",
        user_message="I prefer pytest.",
        assistant_response="Got it.",
    )

    assert result.status == "success"
    assert result.saved_count == 0
    assert result.outcomes[0].action == MemoryAction.FAILED_STORAGE


@pytest.mark.asyncio
async def test_gemini_service_generate_structured_json_retries_on_503():
    with patch("app.services.llm.gemini_service.genai.Client") as mock_client_cls, \
         patch("app.services.llm.gemini_service.settings") as mock_settings, \
         patch("app.services.llm.gemini_service.asyncio.sleep", new_callable=AsyncMock):
        mock_settings.GEMINI_API_KEY = "test-key"
        mock_settings.GEMINI_MODEL = "gemini-test"

        fake_response = MagicMock()
        fake_response.text = '{"candidates": []}'
        err_503 = errors.APIError(503, {"error": {"message": "Overloaded"}})

        mock_generate = AsyncMock(side_effect=[err_503, fake_response])
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = mock_generate
        mock_client_cls.return_value = mock_client

        from app.schemas.memory_extraction import MemoryExtractionPayload

        svc = GeminiService()
        output = await svc.generate_structured_json(
            prompt="Extract memories.",
            response_schema=MemoryExtractionPayload,
        )

        assert output == '{"candidates": []}'
        assert mock_generate.await_count == 2
        assert mock_generate.await_args.kwargs["model"] == "gemini-test"
