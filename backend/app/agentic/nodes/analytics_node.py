
from typing import Any

from app.agentic.agents.analytics import AnalyticsAgent
from app.agentic.dataset_context import dataframe_for_node
from app.agentic.state import AxisWorkflowState


async def analytics_node(state: AxisWorkflowState) -> dict[str, Any]:
    """
    Execute statistical analysis using the Analytics Agent.

    Prefer the processed dataset when available and forward
    the dataset profile from the shared workflow state.
    """

    df = dataframe_for_node(state)

    if df is None:
        raise ValueError("Analytics requires an available dataset.")

    analysis_options = state.get("analysis_options", {})

    correlation_method = analysis_options.get(
        "correlation_method", "pearson"
    )
    group_by = analysis_options.get("group_by")
    metric = analysis_options.get("metric")

    dataset_profile = state.get("dataset_profile")

    agent = AnalyticsAgent()

    result = await agent.analyse_dataset(
        df=df,
        correlation_method=correlation_method,
        group_by=group_by,
        metric=metric,
        dataset_profile=dataset_profile,
    )

    return {
        "analytics_result": result,
        "current_agent": "analytics",
        "execution_trace": ["analytics"],
    }
