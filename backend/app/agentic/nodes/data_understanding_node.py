
import json
from typing import Any

import pandas as pd

from app.agentic.agents.data_understanding import DataUnderstandingAgent
from app.agentic.state import AxisWorkflowState
from app.agentic.tools.dataset_profiling_tools import profile_dataset


def generate_dataset_summary(
    df: pd.DataFrame,
    dataset_profile: dict[str, Any] | None = None,
) -> str:
    """
    Generate a structured dataset summary without including raw records.

    Uses an existing profile when supplied. Otherwise, generates
    a new profile using the dataset profiling tool.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot understand an empty dataset.")

    if dataset_profile is None:
        dataset_profile = profile_dataset(df)

    return json.dumps(
        dataset_profile,
        indent=2,
        default=str,
    )


async def data_understanding_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """
    Execute the Data Understanding Agent within LangGraph.

    Generates a structured dataset profile independently of Gemini,
    stores it in the shared workflow state, and sends it to Gemini
    for further interpretation.
    """

    # Retrieve the original dataset first.
    df = state.get("original_df")

    # Fall back to the processed dataset if necessary.
    if df is None:
        df = state.get("processed_df")

    if df is None:
        raise ValueError(
            "Data Understanding requires an available dataset."
        )

    # Generate the structured profile once.
    dataset_profile = profile_dataset(df)

    # Convert the profile into a JSON summary for the LLM.
    dataset_summary = generate_dataset_summary(
        df,
        dataset_profile,
    )

    # Execute the Data Understanding Agent.
    agent = DataUnderstandingAgent()
    result = await agent.analyse_dataset(dataset_summary)

    # Return structured results to the shared LangGraph state.
    return {
        "dataset_profile": dataset_profile,
        "data_understanding_result": result,
        "current_agent": "data_understanding",
        "execution_trace": ["data_understanding"],
    }
