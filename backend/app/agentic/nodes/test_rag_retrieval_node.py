
from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.nodes.rag_retrieval_node import (
    rag_retrieval_node,
)


@pytest.mark.asyncio
@patch(
    "app.agentic.nodes.rag_retrieval_node.retrieve_rag_context",
    new_callable=AsyncMock,
)
async def test_rag_retrieval_success(mock_retrieve):
    mock_retrieve.return_value = {
        "status": "success",
        "context": "[Source 1]\nDocument: guide.pdf\nContent:\nAXIS documentation.",
        "documents": [
            {
                "file_name": "guide.pdf",
                "chunk_index": 0,
                "text": "AXIS documentation.",
                "score": 0.92,
            }
        ],
        "source_count": 1,
    }

    state = {
        "user_request": "Explain the AXIS architecture.",
        "rag_options": {"enabled": True},
    }

    result = await rag_retrieval_node(state)

    assert result["retrieval_status"] == "success"
    assert "AXIS documentation" in result["retrieved_context"]
    assert len(result["retrieved_documents"]) == 1
    assert result["current_agent"] == "rag_retrieval"
    assert result["execution_trace"] == ["rag_retrieval"]

    mock_retrieve.assert_awaited_once_with(
        query="Explain the AXIS architecture.",
        limit=5,
        document_id=None,
        score_threshold=0.7,
    )


@pytest.mark.asyncio
@patch(
    "app.agentic.nodes.rag_retrieval_node.retrieve_rag_context",
    new_callable=AsyncMock,
)
async def test_rag_retrieval_empty_results(mock_retrieve):
    mock_retrieve.return_value = {
        "status": "empty",
        "context": "",
        "documents": [],
        "source_count": 0,
    }

    result = await rag_retrieval_node({
        "user_request": "Explain an unknown topic.",
        "rag_options": {"enabled": True},
    })

    assert result["retrieval_status"] == "empty"
    assert result["retrieved_context"] == ""
    assert result["retrieved_documents"] == []
    assert result["retrieval_error"] is None


@pytest.mark.asyncio
@patch(
    "app.agentic.nodes.rag_retrieval_node.retrieve_rag_context",
    new_callable=AsyncMock,
)
async def test_rag_retrieval_failure_is_graceful(mock_retrieve):
    mock_retrieve.side_effect = RuntimeError(
        "Vector database unavailable."
    )

    result = await rag_retrieval_node({
        "user_request": "Find relevant documents.",
        "rag_options": {"enabled": True},
    })

    assert result["retrieval_status"] == "error"
    assert result["retrieved_context"] == ""
    assert result["retrieved_documents"] == []
    assert "Vector database unavailable" in result["retrieval_error"]
    assert any(
        "RAG retrieval failed" in error
        for error in result["errors"]
    )


@pytest.mark.asyncio
@patch(
    "app.agentic.nodes.rag_retrieval_node.retrieve_rag_context",
    new_callable=AsyncMock,
)
async def test_rag_retrieval_uses_custom_options(mock_retrieve):
    mock_retrieve.return_value = {
        "status": "empty",
        "context": "",
        "documents": [],
        "source_count": 0,
    }

    state = {
        "user_request": "Search my documents.",
        "rag_options": {
            "enabled": True,
            "limit": 8,
            "document_id": "document-123",
            "score_threshold": 0.85,
        },
    }

    await rag_retrieval_node(state)

    mock_retrieve.assert_awaited_once_with(
        query="Search my documents.",
        limit=8,
        document_id="document-123",
        score_threshold=0.85,
    )


@pytest.mark.asyncio
@patch(
    "app.agentic.nodes.rag_retrieval_node.retrieve_rag_context",
    new_callable=AsyncMock,
)
async def test_rag_retrieval_skips_empty_request(mock_retrieve):
    result = await rag_retrieval_node({
        "user_request": "",
        "rag_options": {"enabled": True},
    })

    assert result["retrieval_status"] == "skipped"
    assert result["retrieved_context"] == ""
    assert result["retrieved_documents"] == []
    assert result["retrieval_error"] is None

    mock_retrieve.assert_not_awaited()


@pytest.mark.asyncio
@patch(
    "app.agentic.nodes.rag_retrieval_node.retrieve_rag_context",
    new_callable=AsyncMock,
)
async def test_rag_retrieval_records_tool_result(mock_retrieve):
    mock_retrieve.return_value = {
        "status": "success",
        "context": "Relevant context.",
        "documents": [{"file_name": "guide.pdf"}],
        "source_count": 1,
    }

    result = await rag_retrieval_node({
        "user_request": "Search documents.",
        "rag_options": {"enabled": True},
    })

    assert result["tool_results"] == [{
        "tool": "rag_retrieval",
        "status": "success",
        "source_count": 1,
    }]
