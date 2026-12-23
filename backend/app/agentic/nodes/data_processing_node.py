
from typing import Any

import pandas as pd

from app.agentic.agents.data_processing import DataProcessingAgent
from app.agentic.state import AxisWorkflowState


async def data_processing_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Data Processing Agent within LangGraph."""

    # Prefer the original dataset to avoid unintentionally
    # processing an already processed version.
    df = state.get("original_df")

    if df is None:
        df = state.get("processed_df")

    if df is None:
        raise ValueError(
            "Data Processing requires an available dataset."
        )

    # Read optional processing configuration.
    processing_options = state.get("processing_options", {})

    remove_duplicates = processing_options.get(
        "remove_duplicates", True
    )
    missing_strategy = processing_options.get(
        "missing_strategy", "none"
    )

    agent = DataProcessingAgent()

    processed_df, processing_report = await agent.process_dataset(
        df=df,
        remove_duplicates=remove_duplicates,
        missing_strategy=missing_strategy,
    )

    return {
        "processed_df": processed_df,
        "data_processing_result": processing_report,
        "current_agent": "data_processing",
        "execution_trace": ["data_processing"],
    }
