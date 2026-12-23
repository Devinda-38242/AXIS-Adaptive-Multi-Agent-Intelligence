
from typing import Any

import pandas as pd

from app.agentic.agents.data_understanding import DataUnderstandingAgent
from app.agentic.state import AxisWorkflowState


def generate_dataset_summary(df: pd.DataFrame) -> str:
    """Generate metadata about a dataset without including raw records."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot understand an empty dataset.")

    summary = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            column: int(count)
            for column, count in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().to_dict(),
    }

    return str(summary)


async def data_understanding_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Data Understanding Agent within LangGraph."""

    df = state.get("original_df")

    if df is None:
        df = state.get("processed_df")

    if df is None:
        raise ValueError(
            "Data Understanding requires an available dataset."
        )

    dataset_summary = generate_dataset_summary(df)

    agent = DataUnderstandingAgent()
    result = await agent.analyse_dataset(dataset_summary)

    return {
        "data_understanding_result": result,
        "current_agent": "data_understanding",
        "execution_trace": ["data_understanding"],
    }
