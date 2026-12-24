
import json
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.nodes.data_understanding_node import (
    data_understanding_node,
    generate_dataset_summary,
)


def create_sample_dataset():
    return pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [30000, 40000, 50000],
    })


def test_generate_dataset_summary():
    df = create_sample_dataset()

    summary = generate_dataset_summary(df)
    parsed_summary = json.loads(summary)

    assert parsed_summary["dataset_overview"]["row_count"] == 3
    assert parsed_summary["dataset_overview"]["column_count"] == 2
    assert "age" in parsed_summary["column_profiles"]
    assert "salary" in parsed_summary["column_profiles"]


def test_generate_dataset_summary_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty dataset"):
        generate_dataset_summary(pd.DataFrame())


def test_generate_dataset_summary_uses_existing_profile():
    df = create_sample_dataset()

    custom_profile = {
        "dataset_overview": {"row_count": 3},
        "profiling_successful": True,
    }

    summary = generate_dataset_summary(df, custom_profile)

    assert json.loads(summary) == custom_profile


@pytest.mark.asyncio
async def test_data_understanding_node():
    df = create_sample_dataset()
    original_df = df.copy(deep=True)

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

        mock_agent.return_value.analyse_dataset.assert_awaited_once()

        summary_sent_to_agent = (
            mock_agent.return_value.analyse_dataset.call_args.args[0]
        )

    parsed_summary = json.loads(summary_sent_to_agent)

    assert result["data_understanding_result"] == (
        "Dataset analysis completed."
    )
    assert result["current_agent"] == "data_understanding"
    assert result["execution_trace"] == ["data_understanding"]

    assert result["dataset_profile"]["profiling_successful"] is True
    assert result["dataset_profile"]["dataset_overview"]["row_count"] == 3

    assert "column_profiles" in parsed_summary
    assert "age" in parsed_summary["column_profiles"]

    pd.testing.assert_frame_equal(df, original_df)


@pytest.mark.asyncio
async def test_data_understanding_uses_processed_dataset():
    df = create_sample_dataset()

    with patch(
        "app.agentic.nodes.data_understanding_node.DataUnderstandingAgent"
    ) as mock_agent:
        mock_agent.return_value.analyse_dataset = AsyncMock(
            return_value="Processed dataset analysed."
        )

        result = await data_understanding_node({
            "user_request": "Understand processed data",
            "processed_df": df,
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["dataset_profile"]["profiling_successful"] is True
    assert result["data_understanding_result"] == (
        "Processed dataset analysed."
    )


@pytest.mark.asyncio
async def test_data_understanding_requires_dataset():
    with pytest.raises(ValueError, match="available dataset"):
        await data_understanding_node({
            "user_request": "Understand my dataset",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })
