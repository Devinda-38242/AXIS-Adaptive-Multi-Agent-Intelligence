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
    assert result["trained_model"] is trained_model
    assert result["current_agent"] == "prediction"
    assert result["execution_trace"] == ["prediction"]

    mock_agent.return_value.predict_dataset.assert_awaited_once_with(
        df=df,
        target_column="score",
        feature_columns=["age"],
        task_type="regression",
        model_name="linear_regression",
        test_size=0.25,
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
        match="Prediction requires target_column",
    ):
        await prediction_node(state)