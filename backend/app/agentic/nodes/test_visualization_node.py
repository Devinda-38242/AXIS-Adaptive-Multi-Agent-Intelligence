from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.nodes.visualization_node import visualization_node


@pytest.mark.asyncio
async def test_visualization_node():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "score": [70, 80, 90],
    })

    chart_requests = [
        {"chart_type": "histogram", "column": "age"},
    ]

    expected_result = {
        "charts": [{"chart_type": "histogram"}],
        "chart_count": 1,
        "chart_errors": [],
        "explanation": "Histogram generated successfully.",
        "explanation_status": "success",
        "explanation_error": None,
    }

    with patch(
        "app.agentic.nodes.visualization_node.VisualizationAgent"
    ) as mock_agent:

        mock_agent.return_value.visualize_dataset = AsyncMock(
            return_value=expected_result
        )

        state = {
            "user_request": "Visualize the dataset",
            "original_df": df,
            "chart_requests": chart_requests,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await visualization_node(state)

    assert result["visualization_result"] == expected_result
    assert result["current_agent"] == "visualization"
    assert result["execution_trace"] == ["visualization"]

    mock_agent.return_value.visualize_dataset.assert_awaited_once_with(
        df=df,
        chart_requests=chart_requests,
    )


@pytest.mark.asyncio
async def test_visualization_node_uses_processed_dataset():
    original_df = pd.DataFrame({"value": [1, 2]})
    processed_df = pd.DataFrame({"value": [1, 2, 3]})

    with patch(
        "app.agentic.nodes.visualization_node.VisualizationAgent"
    ) as mock_agent:

        mock_agent.return_value.visualize_dataset = AsyncMock(
            return_value={"charts": [], "chart_count": 0}
        )

        state = {
            "user_request": "Create charts",
            "original_df": original_df,
            "processed_df": processed_df,
            "chart_requests": [{"chart_type": "histogram"}],
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        await visualization_node(state)

        mock_agent.return_value.visualize_dataset.assert_awaited_once_with(
            df=processed_df,
            chart_requests=[{"chart_type": "histogram"}],
        )


@pytest.mark.asyncio
async def test_visualization_node_requires_dataset():
    state = {
        "user_request": "Visualize data",
        "chart_requests": [{"chart_type": "histogram"}],
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Visualization requires an available dataset",
    ):
        await visualization_node(state)


@pytest.mark.asyncio
async def test_visualization_node_requires_chart_requests():
    df = pd.DataFrame({"value": [1, 2, 3]})

    state = {
        "user_request": "Visualize data",
        "original_df": df,
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="at least one chart request",
    ):
        await visualization_node(state)