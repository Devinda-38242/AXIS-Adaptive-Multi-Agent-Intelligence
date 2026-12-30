
from typing import Any

from docx import Document
from pypdf import PdfReader

from app.agentic.tools.ingestion_validation import (
    open_validated_file,
    validate_input_path,
)
from app.core.config import settings

SUPPORTED_DOCUMENT_FORMATS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
}


def extract_document_text(
    file_path: str,
) -> dict[str, Any]:
    """
    Extract text and metadata from a supported document.

    Supported formats:
    - PDF
    - DOCX
    - TXT
    - Markdown
    """

    path = validate_input_path(file_path, label="Document")
    extension = path.suffix.lower()
    if extension not in SUPPORTED_DOCUMENT_FORMATS:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    with open_validated_file(
        path,
        label="Document",
        maximum_size_bytes=settings.DOCUMENT_MAX_FILE_SIZE_BYTES,
    ) as (path, source, file_size_bytes):
        if file_size_bytes == 0:
            raise ValueError("Document is empty.")

        try:
            if extension == ".pdf":
                try:
                    reader = PdfReader(source)
                except Exception as error:
                    raise ValueError(
                        "Unable to parse document: malformed or unreadable file."
                    ) from error

                if reader.is_encrypted:
                    raise ValueError("Encrypted PDF documents are not supported.")

                extracted_pages = []
                try:
                    for page_number, page in enumerate(reader.pages, start=1):
                        page_text = page.extract_text() or ""
                        if page_text.strip():
                            extracted_pages.append(
                                f"[Page {page_number}]\n{page_text}"
                            )
                except Exception as error:
                    raise ValueError(
                        "Unable to parse document: malformed or unreadable file."
                    ) from error
                text = "\n\n".join(extracted_pages)

            elif extension == ".docx":
                try:
                    document = Document(source)
                    paragraphs = [
                        paragraph.text.strip()
                        for paragraph in document.paragraphs
                        if paragraph.text.strip()
                    ]
                    table_rows = [
                        " | ".join(cell.text.strip() for cell in row.cells)
                        for table in document.tables
                        for row in table.rows
                    ]
                except Exception as error:
                    raise ValueError(
                        "Unable to parse document: malformed or unreadable file."
                    ) from error

                text = "\n".join(paragraphs)
                if table_rows:
                    text += "\n\n" + "\n".join(table_rows)

            else:
                try:
                    text = source.read().decode("utf-8-sig")
                except Exception as error:
                    raise ValueError(
                        "Unable to parse document: malformed or unreadable file."
                    ) from error
        except OSError as error:
            raise ValueError(
                "Unable to parse document: malformed or unreadable file."
            ) from error

        text = text.strip()

        if not text:
            raise ValueError("No extractable text was found in the document.")

        return {
            "success": True,
            "file_name": path.name,
            "file_path": path.name,
            "file_format": extension.lstrip("."),
            "file_size_bytes": file_size_bytes,
            "character_count": len(text),
            "text": text,
        }
