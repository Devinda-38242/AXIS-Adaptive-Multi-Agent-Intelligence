
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader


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

    path = Path(file_path)

    if not file_path.strip():
        raise ValueError("Document path cannot be empty.")

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {path.name}"
        )

    if not path.is_file():
        raise ValueError("The provided path is not a file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_DOCUMENT_FORMATS:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    if path.stat().st_size == 0:
        raise ValueError("Document is empty.")

    text = ""

    if extension == ".pdf":
        reader = PdfReader(str(path))

        if reader.is_encrypted:
            raise ValueError(
                "Encrypted PDF documents are not supported."
            )

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            if page_text.strip():
                extracted_pages.append(
                    f"[Page {page_number}]\n{page_text}"
                )

        text = "\n\n".join(extracted_pages)

    elif extension == ".docx":
        document = Document(str(path))

        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        table_rows = []

        for table in document.tables:
            for row in table.rows:
                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                table_rows.append(" | ".join(cells))

        text = "\n".join(paragraphs)

        if table_rows:
            text += "\n\n" + "\n".join(table_rows)

    elif extension in {".txt", ".md"}:
        text = path.read_text(
            encoding="utf-8-sig"
        )

    text = text.strip()

    if not text:
        raise ValueError(
            "No extractable text was found in the document."
        )

    return {
        "success": True,
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "file_format": extension.lstrip("."),
        "file_size_bytes": path.stat().st_size,
        "character_count": len(text),
        "text": text,
    }
