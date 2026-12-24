
from unittest.mock import AsyncMock, Mock, patch

import pandas as pd
import pytest

from app.agentic.agents.data_processing import DataProcessingAgent


def create_agent(llm_side_effect=None):
    """Create an agent with a mocked Gemini service."""

    mock_llm = Mock()

    mock_llm.generate_text = AsyncMock(
        return_value="Dataset processing explanation."
    )

    if llm_side_effect is not None:
        mock_llm.generate_text.side_effect = llm_side_effect

    with patch(
        "app.agentic.agents.data_processing.get_llm_service",
        return_value=mock_llm,
    ):
        agent = DataProcessingAgent()

    return agent, mock_llm


@pytest.mark.asyncio
async def test_process_dataset_successfully():
    df = pd.DataFrame({
        "category": ["A", "B", None, "A"],
        "value": [10.0, 20.0, None, 10.0],
    })

    original_df = df.copy(deep=True)

    agent, mock_llm = create_agent()

    processed_df, report = await agent.process_dataset(
        df=df,
        remove_duplicates=True,
        missing_strategy="fill",
    )

    assert len(processed_df) == 3
    assert processed_df.isnull().sum().sum() == 0

    assert report["processing_successful"] is True
    assert report["duplicates_found"] == 1
    assert report["remaining_missing_values"] == 0
    assert report["missing_strategy"] == "fill"

    assert "original_inspection" in report
    assert "processed_inspection" in report
    assert report["explanation"] == (
        "Dataset processing explanation."
    )

    mock_llm.generate_text.assert_awaited_once()

    # The original DataFrame must remain unchanged.
    pd.testing.assert_frame_equal(df, original_df)


@pytest.mark.asyncio
async def test_process_dataset_preserves_missing_values_when_strategy_none():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "score": [80.0, None, 90.0],
    })

    agent, _ = create_agent()

    processed_df, report = await agent.process_dataset(
        df=df,
        remove_duplicates=False,
        missing_strategy="none",
    )

    assert len(processed_df) == 3
    assert processed_df["score"].isnull().sum() == 1
    assert report["remaining_missing_values"] == 1
    assert report["missing_strategy"] == "none"


@pytest.mark.asyncio
async def test_process_dataset_drops_rows_with_missing_values():
    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "score": [80.0, None, 90.0],
    })

    agent, _ = create_agent()

    processed_df, report = await agent.process_dataset(
        df=df,
        remove_duplicates=False,
        missing_strategy="drop_rows",
    )

    assert len(processed_df) == 2
    assert processed_df["score"].isnull().sum() == 0
    assert report["rows_removed"] == 1
    assert report["remaining_missing_values"] == 0


@pytest.mark.asyncio
async def test_process_dataset_includes_dataset_profile():
    df = pd.DataFrame({
        "score": [70, 80, 90],
    })

    dataset_profile = {
        "dataset_overview": {
            "row_count": 3,
            "column_count": 1,
        },
        "profiling_successful": True,
    }

    agent, mock_llm = create_agent()

    _, report = await agent.process_dataset(
        df=df,
        dataset_profile=dataset_profile,
    )

    assert report["original_profile"] == dataset_profile

    prompt = mock_llm.generate_text.await_args.args[0]

    assert str(dataset_profile) in prompt
    assert "ORIGINAL DATASET PROFILE" in prompt


@pytest.mark.asyncio
async def test_cleaning_succeeds_when_gemini_fails():
    df = pd.DataFrame({
        "value": [10.0, None, 30.0],
    })

    agent, mock_llm = create_agent(
        llm_side_effect=RuntimeError("Gemini service unavailable")
    )

    processed_df, report = await agent.process_dataset(
        df=df,
        missing_strategy="fill",
    )

    # Python-based cleaning should still succeed.
    assert processed_df["value"].isnull().sum() == 0
    assert report["processing_successful"] is True

    # The report should explain the unavailable AI explanation.
    assert "AI-generated explanation was unavailable" in (
        report["explanation"]
    )
    assert "Gemini service unavailable" in report["explanation"]

    mock_llm.generate_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_dataset_rejects_invalid_input():
    agent, mock_llm = create_agent()

    with pytest.raises(
        TypeError,
        match="Input must be a pandas DataFrame",
    ):
        await agent.process_dataset(
            df=[1, 2, 3],
        )

    mock_llm.generate_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_dataset_rejects_empty_dataframe():
    agent, mock_llm = create_agent()

    with pytest.raises(
        ValueError,
        match="Dataset is empty",
    ):
        await agent.process_dataset(
            df=pd.DataFrame(),
        )

    mock_llm.generate_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_dataset_rejects_invalid_missing_strategy():
    df = pd.DataFrame({
        "value": [10, 20, 30],
    })

    agent, mock_llm = create_agent()

    with pytest.raises(
        ValueError,
        match="Invalid missing strategy",
    ):
        await agent.process_dataset(
            df=df,
            missing_strategy="invalid",
        )

    mock_llm.generate_text.assert_not_awaited()
