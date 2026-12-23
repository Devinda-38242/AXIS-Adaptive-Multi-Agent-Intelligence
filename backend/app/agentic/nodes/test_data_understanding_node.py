
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.nodes.data_understanding_node import (
    data_understanding_node,
    generate_dataset_summary,
)


def test_generate_dataset_summary():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [30000, 40000, 50000],
    })

    summary = generate_dataset_summary(df)

    assert "row_count" in summary
    assert "column_count" in summary
    assert "age" in summary
    assert "salary" in summary
    assert "duplicate_rows" in summary


def test_generate_dataset_summary_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty dataset"):
        generate_dataset_summary(pd.DataFrame())


@pytest.mark.asyncio
async def test_data_understanding_node():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [30000, 40000, 50000],
    })

    with patch(
        "app.agentic.nodes.data_understanding_node.DataUnderstandingAgent"
    ) as mock_agent:
        mock_agent.return_value.analyse_dataset = AsyncMock(
            return_value="Dataset analysis completed."
        )

        result = await data_understanding_node({
            "user_request": "Understand my dataset",
            "original_df": df,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["data_understanding_result"] == (
        "Dataset analysis completed."
    )
    assert result["current_agent"] == "data_understanding"
    assert "data_understanding" in result["execution_trace"]


@pytest.mark.asyncio
async def test_data_understanding_requires_dataset():
    with pytest.raises(ValueError, match="available dataset"):
        await data_understanding_node({
            "user_request": "Understand my dataset",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })
