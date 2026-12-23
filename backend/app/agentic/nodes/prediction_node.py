from typing import Any

import pandas as pd

from app.agentic.agents.prediction import PredictionAgent
from app.agentic.state import AxisWorkflowState


async def prediction_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Prediction Agent within LangGraph."""

    df = state.get("processed_df")

    if df is None:
        df = state.get("original_df")

    if df is None:
        raise ValueError(
            "Prediction requires an available dataset."
        )

    prediction_config = state.get("prediction_config", {})

    target_column = prediction_config.get("target_column")
    feature_columns = prediction_config.get("feature_columns")
    task_type = prediction_config.get("task_type")

    if not target_column or not feature_columns or not task_type:
        raise ValueError(
            "Prediction requires target_column, "
            "feature_columns, and task_type configuration."
        )

    agent = PredictionAgent()

    result = await agent.predict_dataset(
        df=df,
        target_column=target_column,
        feature_columns=feature_columns,
        task_type=task_type,
        model_name=prediction_config.get("model_name"),
        test_size=prediction_config.get("test_size", 0.2),
    )

    trained_model = result.pop("model")

    return {
        "prediction_result": result,
        "trained_model": trained_model,
        "current_agent": "prediction",
        "execution_trace": ["prediction"],
    }