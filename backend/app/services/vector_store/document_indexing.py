
from typing import Any

from app.agentic.tools.document_chunking_tools import chunk_document_text
from app.agentic.tools.document_ingestion_tools import extract_document_text
from app.services.llm.llm_factory import get_llm_service
from app.services.vector_store.document_vector_store import DocumentVectorStore


class DocumentIndexingService:
    """Coordinates document extraction, chunking, embedding, and storage."""

    def __init__(self) -> None:
        self.llm = get_llm_service()
        self.vector_store = DocumentVectorStore()

    async def index_document(
        self,
        file_path: str,
        document_id: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> dict[str, Any]:

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Invalid document ID.")

        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("Invalid file path.")

        extracted = extract_document_text(file_path)

        if not extracted.get("success") or not extracted.get("text"):
            raise ValueError("Document text extraction failed.")

        chunks = chunk_document_text(
            extracted["text"],
            extracted["file_name"],
            chunk_size,
            chunk_overlap,
        )

        if not chunks:
            raise ValueError("Document chunking produced no chunks.")

        embeddings = await self.llm.embed_texts(
            [chunk["text"] for chunk in chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )

        if not embeddings or len(embeddings) != len(chunks):
            raise ValueError(
                "Invalid embedding response: embeddings do not match document chunks."
            )

        self.vector_store.upsert_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

        return {
            "success": True,
            "document_id": document_id,
            "file_name": extracted["file_name"],
            "file_format": extracted["file_format"],
            "chunk_count": len(chunks),
            "indexed_chunks": len(chunks),
            "character_count": extracted.get(
                "character_count",
                len(extracted["text"]),
            ),
            "message": "Document indexed successfully.",
        }
