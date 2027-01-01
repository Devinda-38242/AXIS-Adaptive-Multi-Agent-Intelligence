
import json
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.graph import build_axis_graph


def test_axis_graph_compiles():
    """Test that the AXIS LangGraph workflow compiles."""

    graph = build_axis_graph()

    assert graph is not None


@pytest.mark.asyncio
async def test_axis_graph_execution():
    """Test graph execution when no dataset is provided."""

    graph = build_axis_graph()

    mock_response = {
        "task_type": "data_analysis",
        "execution_plan": ["analytics"],
        "reason": "A dataset is required.",
    }

    with (
        patch("app.agentic.nodes.orchestrator.get_llm_service") as mock_service,
        patch("app.agentic.nodes.response_node.get_llm_service") as mock_response_service,
    ):

        mock_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(mock_response)
        )
        mock_response_service.return_value.generate_structured_json = AsyncMock(
            return_value=json.dumps({"answer": "I can analyse a dataset once you provide it."})
        )

        initial_state = {
            "user_request": "Analyse my dataset",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await graph.ainvoke(initial_state)

    assert result["current_agent"] == "response"
    assert result["workflow_status"] == "completed"
    assert result["execution_plan"] == ["response"]

    assert "provide it" in result["final_response"].lower()
    assert result["dataset_requirement_unmet"] is True

    assert "orchestrator" in result["execution_trace"]
    assert "response" in result["execution_trace"]

    # Reporting should not run without specialist execution.
    assert "reporting" not in result["execution_trace"]


@pytest.mark.asyncio
async def test_multi_agent_workflow_execution():
    """Test sequential execution of specialist and reporting agents."""

    graph = build_axis_graph()

    mock_response = {
        "task_type": "data_analysis",
        "execution_plan": [
            "data_understanding",
            "data_processing",
            "analytics",
        ],
        "reason": "Understand, clean, and analyse the dataset.",
    }

    mock_df = pd.DataFrame({
        "sales": [100, 150, 200, 250, 300],
        "profit": [20, 30, 45, 55, 70],
    })

    with (
        patch(
            "app.agentic.nodes.orchestrator.get_llm_service"
        ) as mock_orchestrator_service,

        patch(
            "app.agentic.nodes.data_understanding_node.DataUnderstandingAgent"
        ) as mock_understanding_agent,

        patch(
            "app.agentic.nodes.data_processing_node.DataProcessingAgent"
        ) as mock_processing_agent,

        patch(
            "app.agentic.nodes.analytics_node.AnalyticsAgent"
        ) as mock_analytics_agent,

        patch(
            "app.agentic.nodes.reporting_node.ReportingAgent"
        ) as mock_reporting_agent,
        patch(
            "app.agentic.nodes.response_node.get_llm_service"
        ) as mock_response_service,
    ):

        # Mock orchestrator.
        mock_orchestrator_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(mock_response)
        )

        # Mock Data Understanding Agent.
        mock_understanding_agent.return_value.analyse_dataset = AsyncMock(
            return_value="Dataset contains 5 rows and 2 columns."
        )

        # Mock Data Processing Agent.
        mock_processing_agent.return_value.process_dataset = AsyncMock(
            return_value=(
                mock_df.copy(),
                {"status": "cleaned"},
            )
        )

        # Mock Analytics Agent.
        mock_analytics_agent.return_value.analyse_dataset = AsyncMock(
            return_value={
                "summary": "Analysis completed."
            }
        )

        # Mock Reporting Agent.
        mock_reporting_agent.return_value.generate_report = AsyncMock(
            return_value={
                "report": (
                    "# AXIS Report\n"
                    "The dataset was understood, cleaned, and analysed."
                ),
                "report_status": "success",
                "report_error": None,
                "missing_sections": [],
                "prepared_data": {},
                "original_agent_results": {},
            }
        )
        mock_response_service.return_value.generate_structured_json = AsyncMock(
            return_value=json.dumps({"answer": "The dataset contains five rows. Analysis completed."})
        )

        initial_state = {
            "user_request": (
                "Understand, clean, and analyse my dataset."
            ),
            "original_df": mock_df,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await graph.ainvoke(initial_state)

    # Verify workflow completion.
    assert result["workflow_status"] == "completed"
    assert result["current_agent"] == "response"

    # Verify execution plan.
    assert result["execution_plan"] == [
        "data_understanding",
        "data_processing",
        "analytics",
        "response",
    ]

    # Verify specialist results.
    assert result["data_understanding_result"] is not None
    assert result["data_processing_result"] is not None
    assert result["analytics_result"] is not None

    # Verify reporting result.
    assert result["reporting_result"]["report_status"] == "success"

    # Verify execution order.
    assert result["execution_trace"] == [
    "dataset_ingestion",
    "orchestrator",
    "rag_retrieval",
    "data_understanding",
    "data_processing",
    "analytics",
    "reporting",
    "response",
]
    
    # Verify dataset ingestion was skipped because a DataFrame already existed.
    assert "dataset_metadata" not in result

    # Verify Reporting Agent was called exactly once.
    mock_reporting_agent.return_value.generate_report.assert_awaited_once()

    # Final response synthesis consumes report output and remains user facing.
    assert result["final_response"] == (
        "The dataset contains five rows. Analysis completed."
    )
    response_prompt = mock_response_service.return_value.generate_structured_json.await_args.args[0]
    assert "The dataset was understood, cleaned, and analysed." in response_prompt
    assert "EXISTING ORCHESTRATOR RESPONSE" not in response_prompt
