
from typing import Any

from app.core.config import settings
from app.services.llm.llm_factory import get_llm_service
from app.services.vector_store.document_vector_store import DocumentVectorStore


class DocumentRetrievalService:
    """Retrieves relevant document chunks using semantic vector search."""

    def __init__(self) -> None:
        self.llm = get_llm_service()
        self.vector_store = DocumentVectorStore()

    async def retrieve_documents(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
        score_threshold: float = 0.7,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("Search limit must be a positive integer.")

        if not isinstance(score_threshold, (int, float)) or isinstance(score_threshold, bool):
            raise ValueError("Score threshold must be numeric.")

        if not 0 <= score_threshold <= 1:
            raise ValueError("Score threshold must be between 0 and 1.")

        embeddings = await self.llm.embed_texts(
            [query.strip()],
            task_type="RETRIEVAL_QUERY",
        )

        if not embeddings or len(embeddings) != 1:
            raise ValueError("Query embedding could not be generated.")

        query_embedding = embeddings[0]

        if len(query_embedding) != settings.GEMINI_EMBEDDING_DIMENSIONS:
            raise ValueError("Query embedding has an invalid dimension.")

        search_results = self.vector_store.search_documents(
            query_embedding=query_embedding,
            limit=limit,
            document_id=document_id,
        )

        relevant_results = []

        for result in search_results:
            score = result.get("score", 0)

            if score < score_threshold:
                continue

            payload = result.get("payload", {})

            relevant_results.append({
                "id": result.get("id"),
                "score": score,
                "document_id": payload.get("document_id"),
                "file_name": payload.get("file_name"),
                "chunk_index": payload.get("chunk_index"),
                "text": payload.get("text", ""),
                "start_index": payload.get("start_index"),
                "end_index": payload.get("end_index"),
            })

        return relevant_results
