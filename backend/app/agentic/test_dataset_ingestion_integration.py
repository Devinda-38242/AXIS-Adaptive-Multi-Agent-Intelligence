
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.graph import build_axis_graph


@pytest.mark.asyncio
async def test_graph_loads_csv_dataset():
    """Verify CSV ingestion through the complete LangGraph workflow."""

    graph = build_axis_graph()

    mock_response = {
        "task_type": "data_analysis",
        "execution_plan": ["analytics"],
        "reason": "Analyse the supplied dataset.",
    }

    with TemporaryDirectory() as temp_dir:

        # Create a temporary CSV file.
        csv_path = Path(temp_dir) / "sales.csv"

        pd.DataFrame({
            "sales": [100, 150, 200, 250],
            "profit": [20, 30, 45, 55],
        }).to_csv(csv_path, index=False)

        with (
            patch(
                "app.agentic.nodes.orchestrator.get_llm_service"
            ) as mock_orchestrator_service,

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
            mock_orchestrator_service.return_value.generate_text = (
                AsyncMock(
                    return_value=json.dumps(mock_response)
                )
            )

            # Mock Analytics Agent.
            mock_analytics_agent.return_value.analyse_dataset = (
                AsyncMock(
                    return_value={
                        "summary": "CSV analysis completed."
                    }
                )
            )

            # Mock Reporting Agent.
            mock_reporting_agent.return_value.generate_report = (
                AsyncMock(
                    return_value={
                        "report": (
                            "# AXIS Report\n"
                            "CSV analysis completed."
                        ),
                        "report_status": "success",
                        "report_error": None,
                        "missing_sections": [],
                        "prepared_data": {},
                        "original_agent_results": {},
                    }
                )
            )
            mock_response_service.return_value.generate_structured_json = AsyncMock(
                return_value=json.dumps({"answer": "CSV analysis completed. The report is ready."})
            )

            initial_state = {
                "user_request": "Analyse my sales dataset.",
                "dataset_reference": str(csv_path),
                "tool_results": [],
                "execution_trace": [],
                "errors": [],
            }

            result = await graph.ainvoke(initial_state)

    # Verify dataset ingestion.
    assert result["original_df"] is not None
    assert len(result["original_df"]) == 4

    assert list(result["original_df"].columns) == [
        "sales",
        "profit",
    ]

    # Verify ingestion metadata.
    metadata = result["dataset_metadata"]

    assert metadata["ingestion_successful"] is True
    assert metadata["rows"] == 4
    assert metadata["column_count"] == 2
    assert metadata["file_format"] == "csv"
    assert metadata["file_name"] == "sales.csv"

    # Verify workflow completion.
    assert result["workflow_status"] == "completed"
    assert result["current_agent"] == "response"

    # Verify execution order.
    assert result["execution_trace"] == [
        "dataset_ingestion",
        "orchestrator",
        "rag_retrieval",
        "analytics",
        "reporting",
        "response",
    ]

    # Verify specialist and reporting results.
    assert result["analytics_result"] is not None

    assert (
        result["reporting_result"]["report_status"]
        == "success"
    )

    # Verify final response.
    assert result["final_response"] == "CSV analysis completed. The report is ready."

    # Verify agent execution.
    mock_analytics_agent.return_value.analyse_dataset.assert_awaited_once()
    mock_reporting_agent.return_value.generate_report.assert_awaited_once()


@pytest.mark.asyncio
async def test_graph_handles_csv_ingestion_failure():
    """Verify missing CSV files are handled gracefully by the graph."""

    graph = build_axis_graph()

    with TemporaryDirectory() as temp_dir:

        missing_csv = Path(temp_dir) / "missing.csv"

        with (
            patch("app.agentic.nodes.orchestrator.get_llm_service") as mock_orchestrator_service,
            patch("app.agentic.nodes.response_node.get_llm_service") as mock_response_service,
        ):
            mock_response_service.return_value.generate_structured_json = AsyncMock(
                return_value=json.dumps({"answer": "I couldn't load that dataset. Please check the file and try again."})
            )

            initial_state = {
                "user_request": "Analyse my dataset.",
                "dataset_reference": str(missing_csv),
                "tool_results": [],
                "execution_trace": [],
                "errors": [],
            }

            result = await graph.ainvoke(initial_state)

    # Orchestrator should bypass Gemini.
    mock_orchestrator_service.assert_not_called()

    # Verify ingestion failure.
    assert result["workflow_status"] == "completed"
    assert result["current_agent"] == "response"

    assert result["execution_plan"] == ["response"]

    assert any(
        "dataset ingestion failed" in error.lower()
        for error in result["errors"]
    )

    # Verify execution order.
    assert result["execution_trace"] == [
        "dataset_ingestion",
        "orchestrator",
        "rag_retrieval",
        "response",
    ]

    # Verify a useful final response.
    assert "couldn't load" in result["final_response"].lower()
    assert result["dataset_ingestion_failed"] is True

    # No dataset analysis or reporting should occur.
    assert result.get("analytics_result") is None
    assert result.get("reporting_result") is None
