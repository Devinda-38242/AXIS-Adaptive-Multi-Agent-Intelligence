
import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.agents.reporting import ReportingAgent


def create_agent_results():
    """Create representative outputs from AXIS agents."""

    return {
        "user_request": "Analyse student performance data",

        "data_understanding": (
            "The dataset contains student performance information."
        ),

        "data_processing": (
            None,
            {
                "original_inspection": {
                    "rows": 100,
                    "columns": 5,
                },
                "processed_inspection": {
                    "rows": 98,
                    "columns": 5,
                },
                "explanation": "Two duplicate rows were removed.",
            },
        ),

        "analytics": {
            "analysis_results": {
                "dataset_overview": {
                    "rows": 98,
                    "columns": 5,
                },
                "descriptive_statistics": {
                    "score_mean": 72.5,
                },
            },
            "explanation": "The average score was 72.5.",
            "explanation_status": "success",
            "explanation_error": None,
        },

        "prediction": {
            "prediction_results": {
                "task_type": "regression",
                "model_name": "linear_regression",
                "mae": 5.2,
                "rmse": 6.1,
                "r2": 0.82,
            },
            "explanation": "The model achieved an R-squared of 0.82.",
            "explanation_status": "success",
            "explanation_error": None,
            "model": object(),
        },

        "visualization": {
            "charts": [
                {
                    "chart_index": 1,
                    "chart_type": "histogram",
                    "title": "Student Score Distribution",
                    "figure": {
                        "data": [
                            {"type": "histogram"}
                        ]
                    },
                }
            ],
            "chart_count": 1,
            "chart_errors": [],
            "explanation": "A histogram was generated.",
            "explanation_status": "success",
            "explanation_error": None,
        },

        "research": {
            "query": "AI in education",
            "research_summary": (
                "Research discusses AI applications in education."
            ),
            "search_status": "success",
            "synthesis_status": "success",
            "sources": [
                {
                    "title": "AI in Higher Education",
                    "doi": "10.1234/example",
                    "url": "https://doi.org/10.1234/example",
                }
            ],
            "provider_errors": [],
        },
    }


def create_agent():
    mock_llm = AsyncMock()
    mock_llm.generate_text = AsyncMock(
        return_value=(
            "# Executive Summary\n"
            "The dataset contains student performance information.\n\n"
            "# Analytical Findings\n"
            "The average score was 72.5."
        )
    )

    with patch(
        "app.agentic.agents.reporting.get_llm_service",
        return_value=mock_llm,
    ):
        agent = ReportingAgent()

    return agent, mock_llm


def test_successful_full_report():
    async def run_test():
        agent, mock_llm = create_agent()
        agent_results = create_agent_results()

        result = await agent.generate_report(agent_results)

        assert result["report_status"] == "success"
        assert result["report"]
        assert result["report_error"] is None
        assert result["missing_sections"] == []

        assert result["original_agent_results"] is agent_results

        mock_llm.generate_text.assert_awaited_once()

    asyncio.run(run_test())


def test_missing_research_is_handled():
    async def run_test():
        agent, mock_llm = create_agent()
        agent_results = create_agent_results()

        agent_results.pop("research")

        result = await agent.generate_report(agent_results)

        assert result["report_status"] == "success"
        assert "Research" in result["missing_sections"]
        assert result["prepared_data"]["research"] is None

        mock_llm.generate_text.assert_awaited_once()

    asyncio.run(run_test())


def test_partial_agent_results_generate_report():
    async def run_test():
        agent, mock_llm = create_agent()

        agent_results = {
            "user_request": "Analyse student performance",
            "data_understanding": "A student dataset was supplied.",
        }

        result = await agent.generate_report(agent_results)

        assert result["report_status"] == "success"
        assert result["prepared_data"]["data_understanding"]
        assert "Analytics" in result["missing_sections"]
        assert "Prediction" in result["missing_sections"]

        mock_llm.generate_text.assert_awaited_once()

    asyncio.run(run_test())


def test_no_usable_results_does_not_call_gemini():
    async def run_test():
        agent, mock_llm = create_agent()

        agent_results = {
            "user_request": "Analyse my dataset",
        }

        result = await agent.generate_report(agent_results)

        assert result["report_status"] == "unavailable"
        assert result["report"] == ""

        mock_llm.generate_text.assert_not_awaited()

    asyncio.run(run_test())


def test_gemini_runtime_error():
    async def run_test():
        agent, mock_llm = create_agent()

        mock_llm.generate_text.side_effect = RuntimeError(
            "Gemini is temporarily overloaded."
        )

        result = await agent.generate_report(
            create_agent_results()
        )

        assert result["report_status"] == "error"
        assert "temporarily overloaded" in result["report_error"]
        assert result["original_agent_results"]

    asyncio.run(run_test())


def test_gemini_empty_response():
    async def run_test():
        agent, mock_llm = create_agent()
        mock_llm.generate_text.return_value = "   "

        result = await agent.generate_report(
            create_agent_results()
        )

        assert result["report_status"] == "unavailable"
        assert result["report"] == ""
        assert "empty" in result["report_error"].lower()

    asyncio.run(run_test())


def test_invalid_input_type():
    async def run_test():
        agent, _ = create_agent()

        with pytest.raises(
            TypeError,
            match="dictionary",
        ):
            await agent.generate_report("invalid")

    asyncio.run(run_test())


def test_empty_input_dictionary():
    async def run_test():
        agent, _ = create_agent()

        with pytest.raises(
            ValueError,
            match="cannot be empty",
        ):
            await agent.generate_report({})

    asyncio.run(run_test())


def test_prediction_model_is_excluded_from_prepared_data():
    async def run_test():
        agent, mock_llm = create_agent()
        agent_results = create_agent_results()

        result = await agent.generate_report(agent_results)

        prepared_prediction = result["prepared_data"]["prediction"]

        assert "model" not in prepared_prediction
        assert "prediction_results" in prepared_prediction

        # The original model remains available in the original results.
        assert "model" in result["original_agent_results"]["prediction"]

        prompt = mock_llm.generate_text.await_args.args[0]

        assert "Unsupported object: " not in prompt

    asyncio.run(run_test())


def test_visualization_figure_is_excluded():
    async def run_test():
        agent, mock_llm = create_agent()
        agent_results = create_agent_results()

        result = await agent.generate_report(agent_results)

        prepared_visualization = (
            result["prepared_data"]["visualization"]
        )

        assert "charts" not in prepared_visualization
        assert len(
            prepared_visualization["chart_summaries"]
        ) == 1

        prompt = mock_llm.generate_text.await_args.args[0]

        assert "Student Score Distribution" in prompt
        assert '"figure"' not in prompt

    asyncio.run(run_test())


def test_research_sources_are_preserved():
    async def run_test():
        agent, mock_llm = create_agent()

        result = await agent.generate_report(
            create_agent_results()
        )

        research = result["prepared_data"]["research"]

        assert research["sources"][0]["doi"] == (
            "10.1234/example"
        )

        prompt = mock_llm.generate_text.await_args.args[0]

        assert "10.1234/example" in prompt

    asyncio.run(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
