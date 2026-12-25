
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.vector_store.document_indexing import DocumentIndexingService

@pytest.fixture
def indexing_service():
    with (
        patch(
            "app.services.vector_store.document_indexing.extract_document_text"
        ) as mock_extract,
        patch(
            "app.services.vector_store.document_indexing.chunk_document_text"
        ) as mock_chunk,
        patch(
            "app.services.vector_store.document_indexing.get_llm_service"
        ) as mock_get_llm,
        patch(
            "app.services.vector_store.document_indexing.DocumentVectorStore"
        ) as mock_store_class,
    ):
        mock_llm = MagicMock()
        mock_llm.embed_texts = AsyncMock(
            return_value=[[0.1] * 768]
        )
        mock_get_llm.return_value = mock_llm

        mock_store = MagicMock()
        mock_store.upsert_document_chunks.return_value = {
            "success": True,
            "document_id": "doc-123",
            "indexed_chunks": 1,
        }
        mock_store_class.return_value = mock_store

        service = DocumentIndexingService()

        yield {
            "service": service,
            "extract": mock_extract,
            "chunk": mock_chunk,
            "llm": mock_llm,
            "store": mock_store,
        }


@pytest.mark.asyncio
async def test_index_document_success(indexing_service):
    mocks = indexing_service

    mocks["extract"].return_value = {
        "success": True,
        "file_name": "guide.pdf",
        "file_path": "documents/guide.pdf",
        "file_format": "pdf",
        "text": "AXIS document content.",
    }

    mocks["chunk"].return_value = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "AXIS document content.",
            "start_index": 0,
            "end_index": 22,
            "character_count": 22,
        }
    ]

    result = await mocks["service"].index_document(
        file_path="documents/guide.pdf",
        document_id="doc-123",
    )

    assert result["success"] is True
    assert result["document_id"] == "doc-123"
    assert result["indexed_chunks"] == 1

    mocks["extract"].assert_called_once_with("documents/guide.pdf")
    mocks["chunk"].assert_called_once()
    mocks["llm"].embed_texts.assert_awaited_once()
    mocks["store"].upsert_document_chunks.assert_called_once()


@pytest.mark.asyncio
async def test_index_document_uses_extracted_text(indexing_service):
    mocks = indexing_service

    mocks["extract"].return_value = {
        "success": True,
        "file_name": "guide.pdf",
        "file_path": "documents/guide.pdf",
        "file_format": "pdf",
        "text": "Extracted document content.",
    }

    mocks["chunk"].return_value = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "Extracted document content.",
        }
    ]

    await mocks["service"].index_document(
        file_path="documents/guide.pdf",
        document_id="doc-123",
    )

    chunk_args = mocks["chunk"].call_args

    assert chunk_args.args[0] == "Extracted document content."


@pytest.mark.asyncio
async def test_index_document_generates_embeddings(indexing_service):
    mocks = indexing_service

    mocks["extract"].return_value = {
        "success": True,
        "file_name": "guide.pdf",
        "file_path": "documents/guide.pdf",
        "file_format": "pdf",
        "text": "Document content.",
    }

    chunks = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "First chunk.",
        },
        {
            "chunk_index": 1,
            "file_name": "guide.pdf",
            "text": "Second chunk.",
        },
    ]

    mocks["chunk"].return_value = chunks
    mocks["llm"].embed_texts.return_value = [
        [0.1] * 768,
        [0.2] * 768,
    ]

    await mocks["service"].index_document(
        file_path="documents/guide.pdf",
        document_id="doc-123",
    )

    embedding_args = mocks["llm"].embed_texts.call_args

    assert embedding_args.args[0] == [
        "First chunk.",
        "Second chunk.",
    ]


@pytest.mark.asyncio
async def test_index_document_stores_embeddings(indexing_service):
    mocks = indexing_service

    mocks["extract"].return_value = {
        "success": True,
        "file_name": "guide.pdf",
        "file_path": "documents/guide.pdf",
        "file_format": "pdf",
        "text": "Document content.",
    }

    chunks = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "Document content.",
        }
    ]

    embeddings = [[0.1] * 768]

    mocks["chunk"].return_value = chunks
    mocks["llm"].embed_texts.return_value = embeddings

    await mocks["service"].index_document(
        file_path="documents/guide.pdf",
        document_id="doc-123",
    )

    mocks["store"].upsert_document_chunks.assert_called_once_with(
        document_id="doc-123",
        chunks=chunks,
        embeddings=embeddings,
    )


@pytest.mark.asyncio
async def test_index_document_rejects_empty_document_id(indexing_service):
    with pytest.raises(ValueError, match="document ID"):
        await indexing_service["service"].index_document(
            file_path="documents/guide.pdf",
            document_id="",
        )


@pytest.mark.asyncio
async def test_index_document_rejects_missing_file_path(indexing_service):
    with pytest.raises(ValueError, match="file path"):
        await indexing_service["service"].index_document(
            file_path="",
            document_id="doc-123",
        )


@pytest.mark.asyncio
async def test_index_document_stops_when_extraction_fails(indexing_service):
    mocks = indexing_service

    mocks["extract"].side_effect = ValueError("No extractable text was found.")

    with pytest.raises(ValueError, match="extractable text"):
        await mocks["service"].index_document(
            file_path="documents/guide.pdf",
            document_id="doc-123",
        )

    mocks["chunk"].assert_not_called()
    mocks["llm"].embed_texts.assert_not_awaited()
    mocks["store"].upsert_document_chunks.assert_not_called()


@pytest.mark.asyncio
async def test_index_document_stops_when_chunking_returns_empty(indexing_service):
    mocks = indexing_service

    mocks["extract"].return_value = {
        "success": True,
        "file_name": "guide.pdf",
        "file_path": "documents/guide.pdf",
        "file_format": "pdf",
        "text": "Document content.",
    }

    mocks["chunk"].return_value = []

    with pytest.raises(ValueError, match="chunks"):
        await mocks["service"].index_document(
            file_path="documents/guide.pdf",
            document_id="doc-123",
        )

    mocks["llm"].embed_texts.assert_not_awaited()
    mocks["store"].upsert_document_chunks.assert_not_called()


@pytest.mark.asyncio
async def test_index_document_rejects_incomplete_embedding_response(indexing_service):
    mocks = indexing_service

    mocks["extract"].return_value = {
        "success": True,
        "file_name": "guide.pdf",
        "file_path": "documents/guide.pdf",
        "file_format": "pdf",
        "text": "Document content.",
    }

    mocks["chunk"].return_value = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "Document content.",
        }
    ]

    mocks["llm"].embed_texts.return_value = []

    with pytest.raises(ValueError, match="embedding"):
        await mocks["service"].index_document(
            file_path="documents/guide.pdf",
            document_id="doc-123",
        )

    mocks["store"].upsert_document_chunks.assert_not_called()
