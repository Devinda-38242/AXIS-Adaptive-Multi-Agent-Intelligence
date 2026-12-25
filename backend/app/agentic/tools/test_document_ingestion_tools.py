
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from docx import Document

from app.agentic.tools import document_ingestion_tools as ingestion


def test_extract_txt_document(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("AXIS document content.", encoding="utf-8")

    result = ingestion.extract_document_text(str(file_path))

    assert result["success"] is True
    assert result["file_name"] == "sample.txt"
    assert result["file_format"] == "txt"
    assert result["text"] == "AXIS document content."
    assert result["character_count"] == len("AXIS document content.")


def test_extract_markdown_document(tmp_path):
    file_path = tmp_path / "sample.md"
    file_path.write_text("# AXIS\n\nDocument content.", encoding="utf-8")

    result = ingestion.extract_document_text(str(file_path))

    assert result["file_format"] == "md"
    assert "# AXIS" in result["text"]


def test_extract_docx_document(tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("AXIS document content.")

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Agent"
    table.rows[0].cells[1].text = "Research"

    document.save(file_path)

    result = ingestion.extract_document_text(str(file_path))

    assert result["file_format"] == "docx"
    assert "AXIS document content." in result["text"]
    assert "Agent | Research" in result["text"]


def test_extract_pdf_document(tmp_path, monkeypatch):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"mock pdf content")

    mock_reader = MagicMock()
    mock_reader.is_encrypted = False

    mock_page = MagicMock()
    mock_page.extract_text.return_value = "AXIS PDF content."

    mock_reader.pages = [mock_page]

    monkeypatch.setattr(
        ingestion,
        "PdfReader",
        lambda _: mock_reader,
    )

    result = ingestion.extract_document_text(str(file_path))

    assert result["file_format"] == "pdf"
    assert "[Page 1]" in result["text"]
    assert "AXIS PDF content." in result["text"]


def test_extract_pdf_skips_empty_pages(tmp_path, monkeypatch):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"mock pdf content")

    page_one = MagicMock()
    page_one.extract_text.return_value = "Page one content."

    page_two = MagicMock()
    page_two.extract_text.return_value = ""

    mock_reader = MagicMock()
    mock_reader.is_encrypted = False
    mock_reader.pages = [page_one, page_two]

    monkeypatch.setattr(
        ingestion,
        "PdfReader",
        lambda _: mock_reader,
    )

    result = ingestion.extract_document_text(str(file_path))

    assert "[Page 1]" in result["text"]
    assert "[Page 2]" not in result["text"]


def test_reject_empty_path():
    with pytest.raises(ValueError, match="path cannot be empty"):
        ingestion.extract_document_text("")


def test_reject_missing_document(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        ingestion.extract_document_text(str(file_path))


def test_reject_directory_instead_of_file(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        ingestion.extract_document_text(str(tmp_path))


def test_reject_unsupported_format(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("a,b\n1,2", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported"):
        ingestion.extract_document_text(str(file_path))


def test_reject_empty_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Document is empty"):
        ingestion.extract_document_text(str(file_path))


def test_reject_encrypted_pdf(tmp_path, monkeypatch):
    file_path = tmp_path / "encrypted.pdf"
    file_path.write_bytes(b"mock pdf content")

    mock_reader = MagicMock()
    mock_reader.is_encrypted = True

    monkeypatch.setattr(
        ingestion,
        "PdfReader",
        lambda _: mock_reader,
    )

    with pytest.raises(ValueError, match="Encrypted PDF"):
        ingestion.extract_document_text(str(file_path))


def test_reject_document_without_extractable_text(tmp_path, monkeypatch):
    file_path = tmp_path / "blank.pdf"
    file_path.write_bytes(b"mock pdf content")

    mock_reader = MagicMock()
    mock_reader.is_encrypted = False
    mock_reader.pages = []

    monkeypatch.setattr(
        ingestion,
        "PdfReader",
        lambda _: mock_reader,
    )

    with pytest.raises(ValueError, match="No extractable text"):
        ingestion.extract_document_text(str(file_path))
