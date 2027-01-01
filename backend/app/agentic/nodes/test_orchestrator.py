
import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agentic.nodes.orchestrator import orchestrator_node


@pytest.mark.asyncio
async def test_orchestrator_routes_analytics():
    response = {
        "task_type": "data_analysis",
        "execution_plan": ["analytics"],
        "reason": "The user requested data analysis.",
    }

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:
        mock_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(response)
        )

        result = await orchestrator_node({
            "user_request": "Analyse my dataset",
            "original_df": object(),
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["execution_plan"] == ["analytics", "response"]
    assert result["task_type"] == "data_analysis"
    assert result["workflow_status"] == "planned"


@pytest.mark.asyncio
async def test_orchestrator_handles_missing_dataset():
    response = {
        "task_type": "data_analysis",
        "execution_plan": ["analytics"],
        "reason": "A dataset is needed.",
    }

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:
        mock_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(response)
        )

        result = await orchestrator_node({
            "user_request": "Analyse my dataset",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["execution_plan"] == ["response"]
    assert result["dataset_requirement_unmet"] is True
    assert "final_response" not in result


@pytest.mark.asyncio
async def test_orchestrator_removes_duplicate_nodes():
    response = {
        "task_type": "data_analysis",
        "execution_plan": ["analytics", "analytics", "response"],
        "reason": "Analysis requested.",
    }

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:
        mock_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(response)
        )

        result = await orchestrator_node({
            "user_request": "Analyse my dataset",
            "original_df": object(),
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["execution_plan"] == ["analytics", "response"]


@pytest.mark.asyncio
async def test_orchestrator_rejects_invalid_node():
    response = {
        "task_type": "data_analysis",
        "execution_plan": ["unknown_node"],
        "reason": "Invalid node.",
    }

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:
        mock_service.return_value.generate_text = AsyncMock(
            return_value=json.dumps(response)
        )

        with pytest.raises(ValueError, match="unknown node"):
            await orchestrator_node({
                "user_request": "Analyse my dataset",
                "original_df": object(),
                "tool_results": [],
                "execution_trace": [],
                "errors": [],
            })


@pytest.mark.asyncio
async def test_orchestrator_handles_markdown_json():
    response = """```json
{
    "task_type": "research",
    "execution_plan": ["research", "response"],
    "reason": "Research requested."
}
```"""

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:
        mock_service.return_value.generate_text = AsyncMock(
            return_value=response
        )

        result = await orchestrator_node({
            "user_request": "Research AI agents",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["execution_plan"] == ["research", "response"]


@pytest.mark.asyncio
async def test_orchestrator_handles_ingestion_failure():
    """Verify ingestion failures bypass Gemini and dataset agents."""

    with patch(
        "app.agentic.nodes.orchestrator.get_llm_service"
    ) as mock_service:

        result = await orchestrator_node({
            "user_request": "Analyse my dataset",
            "workflow_status": "ingestion_failed",
            "original_df": None,
            "processed_df": None,
            "errors": [
                "Dataset ingestion failed: File not found."
            ],
            "tool_results": [],
            "execution_trace": ["dataset_ingestion"],
        })

    mock_service.assert_not_called()

    assert result["execution_plan"] == ["response"]
    assert result["task_type"] == "dataset_ingestion_failure"
    assert result["workflow_status"] == "planned"
    assert result["dataset_ingestion_failed"] is True
    assert "final_response" not in result
