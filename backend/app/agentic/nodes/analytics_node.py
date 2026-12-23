from typing import Any

import pandas as pd

from app.agentic.agents.analytics import AnalyticsAgent
from app.agentic.state import AxisWorkflowState


async def analytics_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Analytics Agent within LangGraph."""

    # Prefer the processed dataset when available.
    df = state.get("processed_df")

    if df is None:
        df = state.get("original_df")

    if df is None:
        raise ValueError(
            "Analytics requires an available dataset."
        )

    # Read optional analysis configuration.
    analysis_options = state.get("analysis_options", {})

    correlation_method = analysis_options.get(
        "correlation_method", "pearson"
    )
    group_by = analysis_options.get("group_by")
    metric = analysis_options.get("metric")

    agent = AnalyticsAgent()

    result = await agent.analyse_dataset(
        df=df,
        correlation_method=correlation_method,
        group_by=group_by,
        metric=metric,
    )

    return {
        "analytics_result": result,
        "current_agent": "analytics",
        "execution_trace": ["analytics"],
    }