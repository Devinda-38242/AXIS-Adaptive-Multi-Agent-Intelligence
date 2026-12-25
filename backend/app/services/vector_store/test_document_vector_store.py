from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
VECTOR = [0.1] * 768

from app.services.vector_store.document_vector_store import (
    DocumentVectorStore,
)


@pytest.fixture
def mock_qdrant():
    with patch(
        "app.services.vector_store.document_vector_store.get_qdrant_client"
    ) as mock_get_client:
        client = MagicMock()
        mock_get_client.return_value = client

        store = DocumentVectorStore()
        yield store, client


def test_create_collection_when_missing(mock_qdrant):
    store, client = mock_qdrant
    client.collection_exists.return_value = False

    store.ensure_collection()

    client.create_collection.assert_called_once()


def test_does_not_recreate_existing_collection(mock_qdrant):
    store, client = mock_qdrant
    client.collection_exists.return_value = True

    store.ensure_collection()

    client.create_collection.assert_not_called()


def test_upsert_document_chunks(mock_qdrant):
    store, client = mock_qdrant
    client.collection_exists.return_value = True

    chunks = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "AXIS document content.",
            "start_index": 0,
            "end_index": 22,
            "character_count": 22,
        }
    ]

    embeddings = [VECTOR]

    result = store.upsert_document_chunks(
        document_id="doc-123",
        chunks=chunks,
        embeddings=embeddings,
    )

    client.upsert.assert_called_once()
    assert result["success"] is True
    assert result["indexed_chunks"] == 1


def test_upsert_preserves_document_metadata(mock_qdrant):
    store, client = mock_qdrant
    client.collection_exists.return_value = True

    chunks = [
        {
            "chunk_index": 0,
            "file_name": "guide.pdf",
            "text": "Document content.",
            "start_index": 0,
            "end_index": 17,
            "character_count": 17,
        }
    ]

    store.upsert_document_chunks(
        document_id="doc-123",
        chunks=chunks,
        embeddings=[VECTOR],
    )

    points = client.upsert.call_args.kwargs["points"]
    payload = points[0].payload

    assert payload["document_id"] == "doc-123"
    assert payload["file_name"] == "guide.pdf"
    assert payload["text"] == "Document content."
    assert payload["chunk_index"] == 0


def test_upsert_rejects_empty_document_id(mock_qdrant):
    store, _ = mock_qdrant

    with pytest.raises(ValueError, match="Document ID"):
        store.upsert_document_chunks(
            document_id="",
            chunks=[{"text": "content"}],
            embeddings=[VECTOR],
        )


def test_upsert_rejects_mismatched_chunks_and_embeddings(mock_qdrant):
    store, _ = mock_qdrant

    with pytest.raises(ValueError, match="number"):
        store.upsert_document_chunks(
            document_id="doc-123",
            chunks=[
                {"text": "first"},
                {"text": "second"},
            ],
            embeddings=[VECTOR],
        )


def test_upsert_rejects_invalid_embedding_dimensions(mock_qdrant):
    store, _ = mock_qdrant

    with pytest.raises(ValueError, match="dimension"):
        store.upsert_document_chunks(
            document_id="doc-123",
            chunks=[{"text": "content"}],
            embeddings=[[0.1, 0.2]],
        )


def test_search_documents(mock_qdrant):
    store, client = mock_qdrant

    client.query_points.return_value = MagicMock(
        points=[
            MagicMock(
                id="point-1",
                score=0.95,
                payload={
                    "document_id": "doc-123",
                    "file_name": "guide.pdf",
                    "text": "Relevant document content.",
                    "chunk_index": 0,
                },
            )
        ]
    )

    results = store.search_documents(
        query_embedding=VECTOR,
        limit=5,
    )

    assert len(results) == 1
    assert results[0]["score"] == 0.95
    assert results[0]["text"] == "Relevant document content."


def test_delete_document(mock_qdrant):
    store, client = mock_qdrant

    result = store.delete_document("doc-123")

    client.delete.assert_called_once()
    assert result["success"] is True


def test_delete_rejects_empty_document_id(mock_qdrant):
    store, _ = mock_qdrant

    with pytest.raises(ValueError, match="Document ID"):
        store.delete_document("")