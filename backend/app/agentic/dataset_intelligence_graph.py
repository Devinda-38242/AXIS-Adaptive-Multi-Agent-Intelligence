"""Gemini-independent LangGraph workflow for persisted dataset intelligence."""

from __future__ import annotations

import json
from typing import Any, NotRequired, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy

from app.agentic.dataset_context import dataframe_for_node
from app.core.logging import get_logger
from app.services.datasets.intelligence_service import DatasetIntelligenceService
from app.services.llm import get_llm_service
from app.services.monitoring.node_instrumentation import instrument_node

logger = get_logger(__name__)


class DatasetIntelligenceState(TypedDict):
    user_request: str
    user_id: str
    dataset_id: str
    analysis_run_id: str
    execution_mode: str
    tool_results: list[dict[str, Any]]
    execution_trace: list[str]
    errors: list[str]
    analysis_result: NotRequired[dict[str, Any]]
    final_response: NotRequired[str]
    current_agent: NotRequired[str]


async def dataset_intelligence_node(
    state: DatasetIntelligenceState,
) -> dict[str, Any]:
    dataframe = dataframe_for_node(
        {"dataset_id": state["dataset_id"], "user_id": state["user_id"]},
        apply_processing=False,
    )
    if dataframe is None:
        raise ValueError("Dataset intelligence could not load the selected dataset.")

    result = DatasetIntelligenceService().analyze(dataframe)
    mode = state.get("execution_mode", "deterministic")
    result["execution_mode"] = mode
    if mode == "ai_enhanced":
        prompt = (
            "Interpret this deterministic dataset analysis without adding "
            "facts, values, sources, or metrics. Separate observed calculations "
            "from recommendations. If evidence is insufficient, say so.\n\n"
            + json.dumps(
                {
                    "dataset_type": result["dataset_type"],
                    "kpis": result["kpis"],
                    "insights": result["insights"],
                    "unavailable_analyses": result["unavailable_analyses"],
                },
                ensure_ascii=False,
                allow_nan=False,
            )[:18_000]
        )
        try:
            interpretation = await get_llm_service().generate_text(prompt)
            if isinstance(interpretation, str) and interpretation.strip():
                result["ai_interpretation"] = interpretation[:12_000]
                result["ai_status"] = "available"
            else:
                result["ai_status"] = "unavailable"
        except Exception as exc:  # noqa: BLE001 - AI is optional for this workflow.
            logger.warning(
                "Optional dataset interpretation unavailable (error_type=%s).",
                type(exc).__name__,
            )
            result["ai_status"] = "unavailable"

    return {
        "analysis_result": result,
        "final_response": "Dataset intelligence analysis completed.",
        "current_agent": "dataset_intelligence",
        "execution_trace": ["dataset_intelligence"],
    }


def build_dataset_intelligence_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    retry_policy: RetryPolicy | None = None,
):
    graph = StateGraph(DatasetIntelligenceState)
    node_kwargs = {"retry_policy": retry_policy} if retry_policy is not None else {}
    graph.add_node(
        "dataset_intelligence",
        instrument_node("dataset_intelligence", dataset_intelligence_node),
        **node_kwargs,
    )
    graph.set_entry_point("dataset_intelligence")
    graph.add_edge("dataset_intelligence", END)
    return graph.compile(checkpointer=checkpointer)
