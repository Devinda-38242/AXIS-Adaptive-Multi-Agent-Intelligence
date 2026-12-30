from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.llm import gemini_service as gemini_module
from app.services.llm.gemini_service import GeminiService


@pytest.fixture
def gemini_service(monkeypatch):
    service = GeminiService.__new__(GeminiService)

    service.client = MagicMock()
    service.client.aio.models.embed_content = AsyncMock()
    monkeypatch.setattr(
        gemini_module,
        "persist_llm_usage_event",
        AsyncMock(),
    )

    return service


@pytest.mark.asyncio
async def test_embed_texts_returns_embedding_vectors(gemini_service):
    mock_response = MagicMock()
    mock_response.embeddings = [
        MagicMock(values=[0.1, 0.2, 0.3]),
        MagicMock(values=[0.4, 0.5, 0.6]),
    ]

    gemini_service.client.aio.models.embed_content.return_value = mock_response

    result = await gemini_service.embed_texts(
        ["First document", "Second document"]
    )

    assert result == [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]


@pytest.mark.asyncio
async def test_embed_texts_uses_document_task_type(gemini_service):
    mock_response = MagicMock()
    mock_response.embeddings = [MagicMock(values=[0.1, 0.2])]

    gemini_service.client.aio.models.embed_content.return_value = mock_response

    await gemini_service.embed_texts(["Document content"])

    call_kwargs = gemini_service.client.aio.models.embed_content.call_args.kwargs

    assert call_kwargs["contents"] == ["Document content"]
    assert call_kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"


@pytest.mark.asyncio
async def test_embed_texts_supports_query_task_type(gemini_service):
    mock_response = MagicMock()
    mock_response.embeddings = [MagicMock(values=[0.1, 0.2])]

    gemini_service.client.aio.models.embed_content.return_value = mock_response

    await gemini_service.embed_texts(
        ["Search query"],
        task_type="RETRIEVAL_QUERY",
    )

    call_kwargs = gemini_service.client.aio.models.embed_content.call_args.kwargs

    assert call_kwargs["config"].task_type == "RETRIEVAL_QUERY"


@pytest.mark.asyncio
async def test_embed_texts_rejects_empty_input(gemini_service):
    with pytest.raises(ValueError, match="cannot be empty"):
        await gemini_service.embed_texts([])


@pytest.mark.asyncio
async def test_embed_texts_rejects_blank_text(gemini_service):
    with pytest.raises(ValueError, match="empty"):
        await gemini_service.embed_texts(["Valid text", "   "])


@pytest.mark.asyncio
async def test_embed_texts_rejects_invalid_task_type(gemini_service):
    with pytest.raises(ValueError, match="task type"):
        await gemini_service.embed_texts(
            ["Document content"],
            task_type="INVALID_TASK",
        )


@pytest.mark.asyncio
async def test_embed_texts_rejects_missing_embeddings(gemini_service):
    mock_response = MagicMock()
    mock_response.embeddings = None

    gemini_service.client.aio.models.embed_content.return_value = mock_response

    with pytest.raises(RuntimeError, match="embedding"):
        await gemini_service.embed_texts(["Document content"])


@pytest.mark.asyncio
async def test_embed_texts_rejects_incomplete_response(gemini_service):
    mock_response = MagicMock()
    mock_response.embeddings = [MagicMock(values=[0.1, 0.2])]

    gemini_service.client.aio.models.embed_content.return_value = mock_response

    with pytest.raises(RuntimeError, match="number of embeddings"):
        await gemini_service.embed_texts(
            ["First document", "Second document"]
        )