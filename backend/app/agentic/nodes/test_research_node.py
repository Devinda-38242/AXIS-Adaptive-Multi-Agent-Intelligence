from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.nodes.research_node import research_node


@pytest.mark.asyncio
async def test_research_node():
    expected_result = {
        "query": "Explain retrieval augmented generation",
        "search_status": "success",
        "source_count": 2,
        "sources": [{"title": "Research Paper"}],
        "research_summary": "Research findings.",
        "synthesis_status": "success",
    }

    with patch(
        "app.agentic.nodes.research_node.ResearchAgent"
    ) as mock_agent:

        mock_agent.return_value.research_topic = AsyncMock(
            return_value=expected_result
        )

        state = {
            "user_request": "Research RAG",
            "research_query": "Explain retrieval augmented generation",
            "research_options": {
                "limit": 5,
                "providers": ["semantic_scholar"],
            },
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await research_node(state)

    assert result["research_result"] == expected_result
    assert result["current_agent"] == "research"
    assert result["execution_trace"] == ["research"]

    mock_agent.return_value.research_topic.assert_awaited_once_with(
        query="Explain retrieval augmented generation",
        limit=5,
        providers=["semantic_scholar"],
    )


@pytest.mark.asyncio
async def test_research_node_uses_default_options():
    with patch(
        "app.agentic.nodes.research_node.ResearchAgent"
    ) as mock_agent:

        mock_agent.return_value.research_topic = AsyncMock(
            return_value={"source_count": 1}
        )

        state = {
            "user_request": "Research machine learning",
            "research_query": "Machine learning",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        await research_node(state)

        mock_agent.return_value.research_topic.assert_awaited_once_with(
            query="Machine learning",
            limit=10,
            providers=None,
        )


@pytest.mark.asyncio
async def test_research_node_requires_query():
    state = {
        "user_request": "Research something",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Research requires a non-empty research query",
    ):
        await research_node(state)


@pytest.mark.asyncio
async def test_research_node_rejects_empty_query():
    state = {
        "user_request": "Research something",
        "research_query": "   ",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Research requires a non-empty research query",
    ):
        await research_node(state)