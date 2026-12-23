from typing import Any

import pandas as pd

from app.agentic.agents.visualization import VisualizationAgent
from app.agentic.state import AxisWorkflowState


async def visualization_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Visualization Agent within LangGraph."""

    df = state.get("processed_df")

    if df is None:
        df = state.get("original_df")

    if df is None:
        raise ValueError(
            "Visualization requires an available dataset."
        )

    chart_requests = state.get("chart_requests", [])

    if not chart_requests:
        raise ValueError(
            "Visualization requires at least one chart request."
        )

    agent = VisualizationAgent()

    result = await agent.visualize_dataset(
        df=df,
        chart_requests=chart_requests,
    )

    return {
        "visualization_result": result,
        "current_agent": "visualization",
        "execution_trace": ["visualization"],
    }