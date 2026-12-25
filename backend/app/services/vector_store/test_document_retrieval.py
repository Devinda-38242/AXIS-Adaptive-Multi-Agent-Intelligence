
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.vector_store.document_retrieval import DocumentRetrievalService


@pytest.fixture
def retrieval_service():
    with (
        patch(
            "app.services.vector_store.document_retrieval.get_llm_service"
        ) as mock_get_llm,
        patch(
            "app.services.vector_store.document_retrieval.DocumentVectorStore"
        ) as mock_vector_store,
    ):
        mock_llm = MagicMock()
        mock_llm.embed_texts = AsyncMock()
        mock_get_llm.return_value = mock_llm

        mock_store = mock_vector_store.return_value

        service = DocumentRetrievalService()

        yield {
            "service": service,
            "llm": mock_llm,
            "vector_store": mock_store,
        }


@pytest.mark.asyncio
async def test_retrieve_documents_success(retrieval_service):
    mocks = retrieval_service

    mocks["llm"].embed_texts.return_value = [[0.1] * 768]

    mocks["vector_store"].search_documents.return_value = [
        {
            "id": "chunk-1",
            "score": 0.92,
            "payload": {
                "document_id": "doc-123",
                "file_name": "guide.pdf",
                "chunk_index": 0,
                "text": "AXIS is an adaptive intelligence platform.",
            },
        }
    ]

    results = await mocks["service"].retrieve_documents(
        query="What is AXIS?"
    )

    assert len(results) == 1
    assert results[0]["text"] == "AXIS is an adaptive intelligence platform."
    assert results[0]["score"] == 0.92


@pytest.mark.asyncio
async def test_retrieve_documents_generates_query_embedding(retrieval_service):
    mocks = retrieval_service

    mocks["llm"].embed_texts.return_value = [[0.1] * 768]
    mocks["vector_store"].search_documents.return_value = []

    await mocks["service"].retrieve_documents(query="What is AXIS?")

    mocks["llm"].embed_texts.assert_awaited_once_with(
        ["What is AXIS?"],
        task_type="RETRIEVAL_QUERY",
    )


@pytest.mark.asyncio
async def test_retrieve_documents_searches_vector_store(retrieval_service):
    mocks = retrieval_service

    embedding = [0.1] * 768
    mocks["llm"].embed_texts.return_value = [embedding]
    mocks["vector_store"].search_documents.return_value = []

    await mocks["service"].retrieve_documents(
        query="Explain agentic AI.",
        limit=5,
    )

    mocks["vector_store"].search_documents.assert_called_once_with(
        query_embedding=embedding,
        limit=5,
        document_id=None,
    )


@pytest.mark.asyncio
async def test_retrieve_documents_supports_document_filter(retrieval_service):
    mocks = retrieval_service

    embedding = [0.1] * 768
    mocks["llm"].embed_texts.return_value = [embedding]
    mocks["vector_store"].search_documents.return_value = []

    await mocks["service"].retrieve_documents(
        query="Explain AXIS.",
        document_id="doc-123",
    )

    mocks["vector_store"].search_documents.assert_called_once_with(
        query_embedding=embedding,
        limit=5,
        document_id="doc-123",
    )


@pytest.mark.asyncio
async def test_retrieve_documents_rejects_empty_query(retrieval_service):
    with pytest.raises(ValueError, match="query"):
        await retrieval_service["service"].retrieve_documents(query="")


@pytest.mark.asyncio
async def test_retrieve_documents_rejects_whitespace_query(retrieval_service):
    with pytest.raises(ValueError, match="query"):
        await retrieval_service["service"].retrieve_documents(query="   ")


@pytest.mark.asyncio
async def test_retrieve_documents_rejects_invalid_limit(retrieval_service):
    with pytest.raises(ValueError, match="limit"):
        await retrieval_service["service"].retrieve_documents(
            query="What is AXIS?",
            limit=0,
        )


@pytest.mark.asyncio
async def test_retrieve_documents_rejects_missing_embedding(retrieval_service):
    mocks = retrieval_service
    mocks["llm"].embed_texts.return_value = []

    with pytest.raises(ValueError, match="embedding"):
        await mocks["service"].retrieve_documents(query="What is AXIS?")

    mocks["vector_store"].search_documents.assert_not_called()


@pytest.mark.asyncio
async def test_retrieve_documents_returns_empty_results(retrieval_service):
    mocks = retrieval_service

    mocks["llm"].embed_texts.return_value = [[0.1] * 768]
    mocks["vector_store"].search_documents.return_value = []

    results = await mocks["service"].retrieve_documents(
        query="Unknown information"
    )

    assert results == []


@pytest.mark.asyncio
async def test_retrieve_documents_filters_low_relevance_results(retrieval_service):
    mocks = retrieval_service

    mocks["llm"].embed_texts.return_value = [[0.1] * 768]

    mocks["vector_store"].search_documents.return_value = [
        {
            "id": "chunk-1",
            "score": 0.91,
            "payload": {
                "document_id": "doc-123",
                "file_name": "guide.pdf",
                "chunk_index": 0,
                "text": "Relevant information.",
            },
        },
        {
            "id": "chunk-2",
            "score": 0.25,
            "payload": {
                "document_id": "doc-456",
                "file_name": "other.pdf",
                "chunk_index": 1,
                "text": "Unrelated information.",
            },
        },
    ]

    results = await mocks["service"].retrieve_documents(
        query="Relevant information"
    )

    assert len(results) == 1
    assert results[0]["text"] == "Relevant information."
