
import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.graph import build_axis_graph


def test_axis_graph_compiles():
    graph = build_axis_graph()
    assert graph is not None


@pytest.mark.asyncio
async def test_axis_graph_execution():
    graph = build_axis_graph()

    mock_response = {
        "task_type": "data_analysis",
        "execution_plan": ["analytics"],
        "reason": "A dataset is required.",
    }

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:
        mock_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(mock_response)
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
    assert "dataset is required" in result["final_response"].lower()
    assert "orchestrator" in result["execution_trace"]
    assert "response" in result["execution_trace"]
