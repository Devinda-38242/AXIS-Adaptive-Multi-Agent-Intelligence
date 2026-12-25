
import pytest

from app.agentic.tools.document_chunking_tools import (
    chunk_document_text,
)


def test_chunk_document_text_basic():
    text = "A" * 2500

    chunks = chunk_document_text(
        text=text,
        file_name="sample.txt",
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert len(chunks) == 3
    assert chunks[0]["file_name"] == "sample.txt"
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["character_count"] == 1000


def test_chunk_overlap_is_preserved():
    text = "A" * 2000

    chunks = chunk_document_text(
        text=text,
        file_name="sample.txt",
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert chunks[0]["text"][-200:] == chunks[1]["text"][:200]


def test_chunk_metadata_is_preserved():
    text = "AXIS document content."

    chunks = chunk_document_text(
        text=text,
        file_name="axis.md",
    )

    assert chunks[0]["file_name"] == "axis.md"
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["start_index"] == 0
    assert chunks[0]["end_index"] == len(text)


def test_chunk_document_text_preserves_all_content():
    text = "AXIS is an adaptive multi-agent intelligence platform."

    chunks = chunk_document_text(
        text=text,
        file_name="axis.txt",
        chunk_size=15,
        chunk_overlap=3,
    )

    reconstructed = chunks[0]["text"]

    for chunk in chunks[1:]:
        reconstructed += chunk["text"][3:]

    assert reconstructed == text


def test_chunk_prefers_paragraph_boundary():
    text = (
        "A" * 500
        + "\n"
        + "B" * 500
    )

    chunks = chunk_document_text(
        text=text,
        file_name="sample.txt",
        chunk_size=600,
        chunk_overlap=100,
    )

    assert len(chunks) >= 2


def test_reject_empty_text():
    with pytest.raises(ValueError, match="cannot be empty"):
        chunk_document_text("", "sample.txt")


def test_reject_empty_file_name():
    with pytest.raises(ValueError, match="File name"):
        chunk_document_text("AXIS content", "")


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_reject_invalid_chunk_size(chunk_size):
    with pytest.raises(ValueError, match="Chunk size"):
        chunk_document_text(
            "AXIS content",
            "sample.txt",
            chunk_size=chunk_size,
        )


@pytest.mark.parametrize("overlap", [-1, True, 1.5])
def test_reject_invalid_overlap(overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_document_text(
            "AXIS content",
            "sample.txt",
            chunk_overlap=overlap,
        )


def test_reject_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError, match="smaller"):
        chunk_document_text(
            "AXIS content",
            "sample.txt",
            chunk_size=100,
            chunk_overlap=100,
        )


def test_short_document_produces_one_chunk():
    text = "AXIS short document."

    chunks = chunk_document_text(
        text=text,
        file_name="short.txt",
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == text


def test_whitespace_is_removed():
    chunks = chunk_document_text(
        text="   AXIS content   ",
        file_name="sample.txt",
    )

    assert chunks[0]["text"] == "AXIS content"


def test_empty_whitespace_document_is_rejected():
    with pytest.raises(ValueError):
        chunk_document_text("   ", "sample.txt")
