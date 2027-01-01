
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.agentic.nodes.prediction_node import prediction_node


@pytest.mark.asyncio
async def test_prediction_node():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "score": [70, 80, 90],
    })

    trained_model = object()

    dataset_profile = {
        "dataset_overview": {
            "row_count": 3,
            "column_count": 2,
        }
    }

    expected_result = {
        "prediction_results": {"accuracy": 0.95},
        "explanation": "Good model performance.",
        "explanation_status": "success",
        "explanation_error": None,
    }

    agent_result = {
        **expected_result,
        "model": trained_model,
    }

    with patch(
        "app.agentic.nodes.prediction_node.PredictionAgent"
    ) as mock_agent:

        mock_agent.return_value.predict_dataset = AsyncMock(
            return_value=agent_result
        )

        state = {
            "user_request": "Predict student scores",
            "original_df": df,
            "dataset_profile": dataset_profile,
            "prediction_config": {
                "target_column": "score",
                "feature_columns": ["age"],
                "task_type": "regression",
                "model_name": "linear_regression",
                "test_size": 0.25,
            },
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        result = await prediction_node(state)

    assert result["prediction_result"] == expected_result
    assert "trained_model" not in result
    assert result["prediction_result"]["explanation"] == "Good model performance."
    assert result["current_agent"] == "prediction"
    assert result["execution_trace"] == ["prediction"]

    mock_agent.return_value.predict_dataset.assert_awaited_once_with(
        df=df,
        target_column="score",
        feature_columns=["age"],
        task_type="regression",
        model_name="linear_regression",
        test_size=0.25,
        dataset_profile=dataset_profile,
    )


@pytest.mark.asyncio
async def test_prediction_node_uses_processed_dataset():
    original_df = pd.DataFrame({"value": [1, 2]})
    processed_df = pd.DataFrame({"value": [1, 2, 3]})

    with patch(
        "app.agentic.nodes.prediction_node.PredictionAgent"
    ) as mock_agent:

        mock_agent.return_value.predict_dataset = AsyncMock(
            return_value={"model": object()}
        )

        state = {
            "user_request": "Predict values",
            "original_df": original_df,
            "processed_df": processed_df,
            "prediction_config": {
                "target_column": "value",
                "feature_columns": ["value"],
                "task_type": "regression",
            },
            "tool_results": [],
            "execution_trace": [],
            "errors": [],
        }

        await prediction_node(state)

        mock_agent.return_value.predict_dataset.assert_awaited_once_with(
            df=processed_df,
            target_column="value",
            feature_columns=["value"],
            task_type="regression",
            model_name=None,
            test_size=0.2,
            dataset_profile=None,
        )


@pytest.mark.asyncio
async def test_prediction_node_requires_dataset():
    state = {
        "user_request": "Predict values",
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Prediction requires an available dataset",
    ):
        await prediction_node(state)


@pytest.mark.asyncio
async def test_prediction_node_requires_configuration():
    df = pd.DataFrame({"value": [1, 2, 3]})

    state = {
        "user_request": "Predict values",
        "original_df": df,
        "tool_results": [],
        "execution_trace": [],
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Prediction requires a valid target_column",
    ):
        await prediction_node(state)


@pytest.mark.asyncio
async def test_prediction_node_rejects_invalid_configuration_type():
    df = pd.DataFrame({"value": [1, 2, 3]})

    state = {
        "original_df": df,
        "prediction_config": "invalid",
    }

    with pytest.raises(
        TypeError,
        match="prediction_config must be a dictionary",
    ):
        await prediction_node(state)


@pytest.mark.asyncio
async def test_prediction_node_rejects_invalid_feature_columns():
    df = pd.DataFrame({"value": [1, 2, 3]})

    state = {
        "original_df": df,
        "prediction_config": {
            "target_column": "value",
            "feature_columns": "value",
            "task_type": "regression",
        },
    }

    with pytest.raises(
        ValueError,
        match="valid feature_columns",
    ):
        await prediction_node(state)


@pytest.mark.asyncio
async def test_prediction_node_rejects_empty_dataset():
    df = pd.DataFrame()

    state = {
        "original_df": df,
        "prediction_config": {
            "target_column": "value",
            "feature_columns": ["value"],
            "task_type": "regression",
        },
    }

    with pytest.raises(
        ValueError,
        match="empty dataset",
    ):
        await prediction_node(state)


@pytest.mark.asyncio
async def test_prediction_node_rejects_non_dataframe():
    state = {
        "original_df": [1, 2, 3],
        "prediction_config": {
            "target_column": "value",
            "feature_columns": ["value"],
            "task_type": "regression",
        },
    }

    with pytest.raises(
        ValueError,
        match="available Pandas DataFrame",
    ):
        await prediction_node(state)
