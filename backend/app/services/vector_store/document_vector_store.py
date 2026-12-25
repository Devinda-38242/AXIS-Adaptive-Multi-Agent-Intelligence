from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models

from app.core.config import settings
from app.services.vector_store.qdrant_service import get_qdrant_client


class DocumentVectorStore:
    """Manage document embeddings and metadata in Qdrant."""

    def __init__(self) -> None:
        self.client = get_qdrant_client()
        self.collection_name = "axis_documents"
        self.vector_size = settings.GEMINI_EMBEDDING_DIMENSIONS

    def ensure_collection(self) -> None:
        """Create the document collection if it does not exist."""

        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert_document_chunks(
        self,
        document_id: str,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> dict[str, Any]:
        """Store document chunks and their corresponding embeddings."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        if not chunks:
            raise ValueError("Document chunks cannot be empty.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        for embedding in embeddings:
            if (
                not isinstance(embedding, list)
                or len(embedding) != self.vector_size
                or any(not isinstance(value, (int, float)) for value in embedding)
            ):
                raise ValueError(
                    f"Embedding dimension must be {self.vector_size}."
                )

        points = []

        for chunk, embedding in zip(chunks, embeddings):
            if not isinstance(chunk, dict) or not chunk.get("text", "").strip():
                raise ValueError("Every chunk must contain non-empty text.")

            chunk_index = chunk.get("chunk_index")

            if not isinstance(chunk_index, int) or isinstance(chunk_index, bool):
                raise ValueError("Every chunk must have a valid chunk index.")

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"axis:{document_id}:{chunk_index}",
                )
            )

            payload = {
                "document_id": document_id,
                "chunk_index": chunk_index,
                "file_name": chunk.get("file_name", ""),
                "text": chunk["text"],
                "start_index": chunk.get("start_index"),
                "end_index": chunk.get("end_index"),
                "character_count": chunk.get("character_count"),
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            )

        self.ensure_collection()

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        return {
            "success": True,
            "document_id": document_id,
            "indexed_chunks": len(points),
        }

    def search_documents(
        self,
        query_embedding: list[float],
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant document chunks."""

        if (
            not isinstance(query_embedding, list)
            or len(query_embedding) != self.vector_size
            or any(
                not isinstance(value, (int, float))
                for value in query_embedding
            )
        ):
            raise ValueError(
                f"Query embedding dimension must be {self.vector_size}."
            )

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")

        query_filter = None

        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("Document ID cannot be empty.")

            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        results = []

        for point in response.points:
            payload = point.payload or {}

            results.append(
                {
                    "id": str(point.id),
                    "score": float(point.score),
                    **payload,
                }
            )

        return results

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Delete all chunks belonging to a document."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

        return {
            "success": True,
            "document_id": document_id,
        }