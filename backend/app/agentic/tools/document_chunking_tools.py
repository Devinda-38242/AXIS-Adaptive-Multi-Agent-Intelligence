
from typing import Any


def chunk_document_text(
    text: str,
    file_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """
    Split document text into overlapping chunks.

    Each chunk retains its source document and position metadata.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Document text cannot be empty.")

    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("File name cannot be empty.")

    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("Chunk size must be a positive integer.")

    if (
        not isinstance(chunk_overlap, int)
        or isinstance(chunk_overlap, bool)
        or chunk_overlap < 0
    ):
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    cleaned_text = text.strip()

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(cleaned_text):
        end = min(start + chunk_size, len(cleaned_text))

        # Prefer a natural paragraph or sentence boundary.
        if end < len(cleaned_text):
            boundary = cleaned_text.rfind(
                "\n",
                start + chunk_size // 2,
                end,
            )

            if boundary == -1:
                boundary = cleaned_text.rfind(
                    ". ",
                    start + chunk_size // 2,
                    end,
                )

            if boundary != -1:
                end = boundary + 1

        chunk_text = cleaned_text[start:end].strip()

        if chunk_text:
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "file_name": file_name,
                    "text": chunk_text,
                    "start_index": start,
                    "end_index": end,
                    "character_count": len(chunk_text),
                }
            )

            chunk_index += 1

        if end >= len(cleaned_text):
            break

        next_start = end - chunk_overlap

        if next_start <= start:
            next_start = start + 1

        start = next_start

    return chunks
