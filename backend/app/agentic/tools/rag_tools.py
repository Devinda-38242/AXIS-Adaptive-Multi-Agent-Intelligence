from typing import Any

from app.services.vector_store.document_retrieval import (
    DocumentRetrievalService,
)


async def retrieve_rag_context(
    query: str,
    limit: int = 5,
    document_id: str | None = None,
    score_threshold: float = 0.7,
) -> dict[str, Any]:
    """
    Retrieve relevant document chunks and format them
    into source-aware context for AXIS agents.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("RAG query must be a non-empty string.")

    retrieval_service = DocumentRetrievalService()

    documents = await retrieval_service.retrieve_documents(
        query=query.strip(),
        limit=limit,
        document_id=document_id,
        score_threshold=score_threshold,
    )

    if not documents:
        return {
            "status": "empty",
            "context": "",
            "documents": [],
            "source_count": 0,
        }

    context_sections = []

    for index, document in enumerate(documents, start=1):
        file_name = document.get("file_name") or "Unknown document"
        chunk_index = document.get("chunk_index", "Unknown")
        text = document.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        context_sections.append(
            f"[Source {index}]\n"
            f"Document: {file_name}\n"
            f"Chunk: {chunk_index}\n"
            f"Relevance score: {document.get('score', 0):.4f}\n"
            f"Content:\n{text.strip()}"
        )

    if not context_sections:
        return {
            "status": "empty",
            "context": "",
            "documents": [],
            "source_count": 0,
        }

    return {
        "status": "success",
        "context": "\n\n".join(context_sections),
        "documents": documents,
        "source_count": len(context_sections),
    }