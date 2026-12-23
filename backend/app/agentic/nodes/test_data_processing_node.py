from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.nodes.data_processing_node import (
    data_processing_node,
)


@pytest.mark.asyncio
async def test_data_processing_node():
    original_df = pd.DataFrame({
        "name": ["Alice", "Bob", "Alice"],
        "age": [25, 30, 25],
    })

    processed_df = pd.DataFrame({
        "name": ["Alice", "Bob"],
        "age": [25, 30],
    })

    processing_report = {
        "duplicates_removed": 1,
        "explanation": "Duplicate rows were removed.",
    }

    with patch(
        "app.agentic.nodes.data_processing_node.DataProcessingAgent"
    ) as mock_agent:

        mock_agent.return_value.process_dataset = AsyncMock(
            return_value=(processed_df, processing_report)
        )

        state = {
            "user_request": "Clean the dataset",
            "original_df": original_df,
            "processing_options": {
                "remove_duplicates": True,
                "missing_strategy": "none",
            },
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await data_processing_node(state)

    assert result["processed_df"].equals(processed_df)
    assert result["data_processing_result"] == processing_report
    assert result["current_agent"] == "data_processing"
    assert "data_processing" in result["execution_trace"]

    # Confirm that the original dataset remains unchanged.
    assert len(original_df) == 3


@pytest.mark.asyncio
async def test_data_processing_node_uses_default_options():
    df = pd.DataFrame({"value": [10, 20, 30]})

    with patch(
        "app.agentic.nodes.data_processing_node.DataProcessingAgent"
    ) as mock_agent:

        mock_agent.return_value.process_dataset = AsyncMock(
            return_value=(df, {"explanation": "No changes required."})
        )

        state = {
            "user_request": "Process dataset",
            "original_df": df,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        await data_processing_node(state)

        mock_agent.return_value.process_dataset.assert_awaited_once_with(
            df=df,
            remove_duplicates=True,
            missing_strategy="none",
        )


@pytest.mark.asyncio
async def test_data_processing_node_requires_dataset():
    state = {
        "user_request": "Clean dataset",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Data Processing requires an available dataset",
    ):
        await data_processing_node(state)