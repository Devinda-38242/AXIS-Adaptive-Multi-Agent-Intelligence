
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.agents.research import ResearchAgent


SAMPLE_SOURCES = [
    {
        "provider": "openalex",
        "source_id": "https://openalex.org/W123",
        "title": "Artificial Intelligence in Higher Education",
        "authors": ["Jane Smith", "John Doe"],
        "publication_year": 2024,
        "venue": "Journal of Educational Technology",
        "doi": "10.1234/example.2024",
        "url": "https://doi.org/10.1234/example.2024",
        "abstract": (
            "This study investigates the use of artificial intelligence "
            "in higher education and its impact on student learning."
        ),
        "cited_by_count": 15,
    }
]


def create_search_result(
    sources=None,
    provider_errors=None,
    search_status="success",
):
    sources = SAMPLE_SOURCES if sources is None else sources

    return {
        "query": "AI in higher education",
        "providers_searched": ["openalex", "crossref"],
        "result_count": len(sources),
        "results": sources,
        "provider_errors": provider_errors or [],
        "search_status": search_status,
    }


def create_agent():
    mock_llm = AsyncMock()
    mock_llm.generate_text = AsyncMock(
        return_value=(
            "## Research Overview\n"
            "The available research investigates AI in higher education.\n\n"
            "## Key Findings\n"
            "The supplied abstract discusses student learning."
        )
    )

    with patch(
        "app.agentic.agents.research.get_llm_service",
        return_value=mock_llm,
    ):
        agent = ResearchAgent()

    return agent, mock_llm


def test_successful_research_synthesis():
    async def run_test():
        agent, mock_llm = create_agent()

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(),
        ) as mock_search:

            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["search_status"] == "success"
        assert result["source_count"] == 1
        assert result["synthesis_status"] == "success"
        assert result["research_summary"]
        assert result["synthesis_error"] is None

        assert result["sources"][0]["doi"] == (
            "10.1234/example.2024"
        )

        mock_search.assert_awaited_once()
        mock_llm.generate_text.assert_awaited_once()

    asyncio.run(run_test())


def test_no_sources_does_not_call_gemini():
    async def run_test():
        agent, mock_llm = create_agent()

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(
                sources=[],
                search_status="no_results",
            ),
        ):
            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["source_count"] == 0
        assert result["search_status"] == "no_results"
        assert result["synthesis_status"] == "unavailable"
        assert result["research_summary"] == ""

        mock_llm.generate_text.assert_not_awaited()

    asyncio.run(run_test())


def test_provider_failure_with_partial_sources():
    async def run_test():
        agent, mock_llm = create_agent()

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(
                provider_errors=[
                    {
                        "provider": "crossref",
                        "error": "Temporary provider failure",
                    }
                ],
            ),
        ):
            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["source_count"] == 1
        assert result["synthesis_status"] == "success"
        assert len(result["provider_errors"]) == 1

        mock_llm.generate_text.assert_awaited_once()

    asyncio.run(run_test())


def test_all_providers_unavailable():
    async def run_test():
        agent, mock_llm = create_agent()

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(
                sources=[],
                provider_errors=[
                    {
                        "provider": "openalex",
                        "error": "Connection failed",
                    },
                    {
                        "provider": "crossref",
                        "error": "Connection failed",
                    },
                ],
                search_status="unavailable",
            ),
        ):
            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["search_status"] == "unavailable"
        assert result["source_count"] == 0
        assert result["synthesis_status"] == "unavailable"
        assert len(result["provider_errors"]) == 2

        mock_llm.generate_text.assert_not_awaited()

    asyncio.run(run_test())


def test_gemini_runtime_error_preserves_sources():
    async def run_test():
        agent, mock_llm = create_agent()

        mock_llm.generate_text.side_effect = RuntimeError(
            "Gemini is temporarily overloaded."
        )

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(),
        ):
            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["source_count"] == 1
        assert result["sources"][0]["doi"] == (
            "10.1234/example.2024"
        )
        assert result["synthesis_status"] == "error"
        assert "temporarily overloaded" in result["synthesis_error"]
        assert result["research_summary"] == ""

    asyncio.run(run_test())


def test_gemini_empty_response():
    async def run_test():
        agent, mock_llm = create_agent()
        mock_llm.generate_text.return_value = "   "

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(),
        ):
            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["source_count"] == 1
        assert result["synthesis_status"] == "unavailable"
        assert result["research_summary"] == ""
        assert "empty" in result["synthesis_error"].lower()

    asyncio.run(run_test())


def test_empty_query_is_rejected():
    async def run_test():
        agent, _ = create_agent()

        with pytest.raises(
            ValueError,
            match="non-empty string",
        ):
            await agent.research_topic("   ")

    asyncio.run(run_test())


def test_non_string_query_is_rejected():
    async def run_test():
        agent, _ = create_agent()

        with pytest.raises(
            ValueError,
            match="non-empty string",
        ):
            await agent.research_topic(None)

    asyncio.run(run_test())


def test_research_query_is_trimmed():
    async def run_test():
        agent, _ = create_agent()

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(),
        ) as mock_search:

            result = await agent.research_topic(
                "  AI in higher education  "
            )

        assert result["query"] == "AI in higher education"

        mock_search.assert_awaited_once_with(
            query="  AI in higher education  ",
            limit=10,
            providers=None,
        )

    asyncio.run(run_test())


def test_source_records_are_preserved():
    async def run_test():
        agent, _ = create_agent()

        with patch(
            "app.agentic.agents.research.search_research_sources",
            new_callable=AsyncMock,
            return_value=create_search_result(),
        ):
            result = await agent.research_topic(
                "AI in higher education"
            )

        assert result["sources"] == SAMPLE_SOURCES

    asyncio.run(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
