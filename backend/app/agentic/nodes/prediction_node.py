
from typing import Any

import pandas as pd

from app.agentic.agents.prediction import PredictionAgent
from app.agentic.dataset_context import dataframe_for_node
from app.agentic.state import AxisWorkflowState


async def prediction_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Prediction Agent within LangGraph."""

    df = dataframe_for_node(state)

    if df is None:
        raise ValueError(
            "Prediction requires an available dataset."
        )

    if not isinstance(df, pd.DataFrame):
        raise ValueError(  # noqa: TRY004 - preserve the established node validation contract.
            "Prediction requires an available Pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Prediction cannot process an empty dataset."
        )

    prediction_config = state.get("prediction_config", {})

    if not isinstance(prediction_config, dict):
        raise TypeError(
            "prediction_config must be a dictionary."
        )

    target_column = prediction_config.get("target_column")
    feature_columns = prediction_config.get("feature_columns")
    task_type = prediction_config.get("task_type")

    if (
        not isinstance(target_column, str)
        or not target_column.strip()
    ):
        raise ValueError(
            "Prediction requires a valid target_column."
        )

    if (
        not isinstance(feature_columns, list)
        or not feature_columns
        or not all(
            isinstance(column, str) and column.strip()
            for column in feature_columns
        )
    ):
        raise ValueError(
            "Prediction requires a valid feature_columns list."
        )

    if not isinstance(task_type, str) or not task_type.strip():
        raise ValueError(
            "Prediction requires a valid task_type."
        )

    dataset_profile = state.get("dataset_profile")

    agent = PredictionAgent()

    result = await agent.predict_dataset(
        df=df,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type=task_type,
        model_name=prediction_config.get("model_name"),
        test_size=prediction_config.get("test_size", 0.2),
        dataset_profile=dataset_profile,
    )

    # The model object is runtime-only and is not used by later graph nodes.
    # Keep its metrics/results, but never checkpoint the sklearn estimator.
    result.pop("model", None)

    return {
        "prediction_result": result,
        "current_agent": "prediction",
        "execution_trace": ["prediction"],
    }
