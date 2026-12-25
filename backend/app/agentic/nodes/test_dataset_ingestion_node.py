from unittest.mock import patch

import pandas as pd
import pytest

from app.agentic.nodes.dataset_ingestion_node import (
    dataset_ingestion_node,
)


def create_sample_dataset():
    return pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [30000, 40000, 50000],
    })


@pytest.mark.asyncio
async def test_dataset_ingestion_success():
    df = create_sample_dataset()

    metadata = {
        "file_name": "students.csv",
        "file_format": "csv",
        "rows": 3,
        "column_count": 2,
        "ingestion_successful": True,
    }

    with patch(
        "app.agentic.nodes.dataset_ingestion_node.load_dataset",
        return_value=(df, metadata),
    ) as mock_loader:

        result = await dataset_ingestion_node({
            "user_request": "Analyse my dataset",
            "dataset_reference": "students.csv",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    mock_loader.assert_called_once_with("students.csv")

    pd.testing.assert_frame_equal(
        result["original_df"],
        df,
    )

    assert result["dataset_metadata"] == metadata
    assert result["current_agent"] == "dataset_ingestion"
    assert result["workflow_status"] == "dataset_loaded"
    assert result["execution_trace"] == ["dataset_ingestion"]
    assert result["tool_results"][0]["status"] == "success"


@pytest.mark.asyncio
async def test_dataset_ingestion_skips_existing_original_dataset():
    df = create_sample_dataset()

    with patch(
        "app.agentic.nodes.dataset_ingestion_node.load_dataset"
    ) as mock_loader:

        result = await dataset_ingestion_node({
            "user_request": "Analyse my dataset",
            "original_df": df,
            "dataset_reference": "students.csv",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    mock_loader.assert_not_called()

    assert result["current_agent"] == "dataset_ingestion"
    assert result["tool_results"][0]["status"] == "skipped"


@pytest.mark.asyncio
async def test_dataset_ingestion_skips_existing_processed_dataset():
    df = create_sample_dataset()

    with patch(
        "app.agentic.nodes.dataset_ingestion_node.load_dataset"
    ) as mock_loader:

        result = await dataset_ingestion_node({
            "user_request": "Analyse processed data",
            "processed_df": df,
            "dataset_reference": "students.csv",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    mock_loader.assert_not_called()

    assert result["tool_results"][0]["status"] == "skipped"


@pytest.mark.asyncio
async def test_dataset_ingestion_without_file_reference():
    with patch(
        "app.agentic.nodes.dataset_ingestion_node.load_dataset"
    ) as mock_loader:

        result = await dataset_ingestion_node({
            "user_request": "Research AI agents",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    mock_loader.assert_not_called()

    assert result["current_agent"] == "dataset_ingestion"
    assert result["tool_results"][0]["status"] == "skipped"
    assert "No dataset file" in result["tool_results"][0]["message"]


@pytest.mark.asyncio
async def test_dataset_ingestion_handles_file_not_found():
    with patch(
        "app.agentic.nodes.dataset_ingestion_node.load_dataset",
        side_effect=FileNotFoundError("File does not exist."),
    ):

        result = await dataset_ingestion_node({
            "user_request": "Analyse my dataset",
            "dataset_reference": "missing.csv",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["workflow_status"] == "ingestion_failed"
    assert result["current_agent"] == "dataset_ingestion"
    assert "Dataset ingestion failed" in result["errors"][0]
    assert result["tool_results"][0]["status"] == "failed"


@pytest.mark.asyncio
async def test_dataset_ingestion_handles_invalid_file():
    with patch(
        "app.agentic.nodes.dataset_ingestion_node.load_dataset",
        side_effect=ValueError("Unsupported file format."),
    ):

        result = await dataset_ingestion_node({
            "user_request": "Analyse my dataset",
            "dataset_reference": "students.pdf",
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        })

    assert result["workflow_status"] == "ingestion_failed"
    assert "Unsupported file format" in result["errors"][0]
    assert result["tool_results"][0]["status"] == "failed"
    
    
    

