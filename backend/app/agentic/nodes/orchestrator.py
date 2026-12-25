
import json
import re
from typing import Any

from app.agentic.state import AxisWorkflowState
from app.services.llm import get_llm_service


ALLOWED_NODES = {
    "data_understanding",
    "data_processing",
    "analytics",
    "prediction",
    "visualization",
    "research",
    "reporting",
    "response",
}

DATASET_NODES = {
    "data_understanding",
    "data_processing",
    "analytics",
    "prediction",
    "visualization",
}


async def orchestrator_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Analyse the request and create a validated execution plan."""

    user_request = state["user_request"]

    # Stop dataset operations when ingestion has failed.
    ingestion_failed = (
        state.get("workflow_status") == "ingestion_failed"
        and state.get("original_df") is None
        and state.get("processed_df") is None
    )

    if ingestion_failed:
        return {
            "task_type": "dataset_ingestion_failure",
            "execution_plan": ["response"],
            "reason": "Dataset ingestion failed.",
            "current_agent": "orchestrator",
            "workflow_status": "planned",
            "execution_trace": ["orchestrator"],
            "final_response": (
                "I couldn't load your dataset. Please check that "
                "the file exists, uses CSV or XLSX format, and "
                "contains valid data. Then try again."
            ),
        }

    dataset_available = (
        state.get("original_df") is not None
        or state.get("processed_df") is not None
    )

    prompt = f"""
You are the task orchestrator for AXIS.

Available nodes:
- data_understanding: Understand dataset structure and quality.
- data_processing: Clean or transform a dataset.
- analytics: Perform statistical analysis.
- prediction: Perform machine learning.
- visualization: Generate charts.
- research: Research external topics.
- response: Handle general conversation.

Rules:
1. Select only relevant nodes.
2. Multiple nodes may be selected when necessary.
3. Never select dataset nodes without an available dataset.
4. If dataset operations are requested without a dataset,
   select only response and explain why.
5. Always include response as the final node.
6. Do not select reporting. Reporting is added automatically
   by the workflow router when specialist work is completed.
7. Return valid JSON only.

Dataset available: {dataset_available}

User request:
{user_request}

Return:
{{
    "task_type": "short_category",
    "execution_plan": ["node_name"],
    "reason": "Brief explanation"
}}
"""

    llm = get_llm_service()
    raw_response = await llm.generate_text(prompt)

    try:
        # Support JSON responses wrapped in Markdown fences.
        cleaned_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_response.strip(),
            flags=re.IGNORECASE,
        )

        result = json.loads(cleaned_response)

        task_type = result["task_type"]
        execution_plan = result["execution_plan"]
        reason = result["reason"]

        if not isinstance(task_type, str) or not task_type.strip():
            raise ValueError("Invalid task type.")

        if not isinstance(reason, str):
            raise ValueError("Invalid execution reason.")

        if not isinstance(execution_plan, list):
            raise ValueError("Execution plan must be a list.")

        if not execution_plan:
            raise ValueError("Execution plan cannot be empty.")

        if any(
            not isinstance(node, str) or node not in ALLOWED_NODES
            for node in execution_plan
        ):
            raise ValueError(
                "Execution plan contains an unknown node."
            )

        # Remove duplicates while preserving order.
        execution_plan = list(dict.fromkeys(execution_plan))

        # Reporting is managed by the workflow router.
        execution_plan = [
            node for node in execution_plan
            if node not in {"reporting", "response"}
        ]

        # Ensure response is always the final planned node.
        execution_plan.append("response")

        # Gracefully handle missing datasets.
        if not dataset_available and any(
            node in DATASET_NODES
            for node in execution_plan
        ):
            execution_plan = ["response"]

            reason = (
                "A dataset is required for this operation. "
                "Please provide a dataset first."
            )

        return {
            "task_type": task_type.strip(),
            "execution_plan": execution_plan,
            "current_agent": "orchestrator",
            "workflow_status": "planned",
            "execution_trace": ["orchestrator"],
            "final_response": (
                reason
                if execution_plan == ["response"]
                else ""
            ),
        }

    except (
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"Orchestrator returned an invalid execution plan: {exc}"
        ) from exc


def route_to_next_node(state: dict) -> str:
    """
    Determine the next node in the execution plan.

    Automatically routes specialist workflows through
    the Reporting Agent before generating the final response.
    """

    execution_plan = state.get("execution_plan", [])
    current_agent = state.get("current_agent")

    # Both the orchestrator and RAG retrieval lead
    # to the first node in the execution plan.
    if current_agent in {"orchestrator", "rag_retrieval"}:
        next_node = (
            execution_plan[0]
            if execution_plan
            else "response"
        )

    elif current_agent in execution_plan:
        current_index = execution_plan.index(current_agent)
        next_index = current_index + 1

        if next_index < len(execution_plan):
            next_node = execution_plan[next_index]
        else:
            next_node = "response"

    else:
        next_node = "response"

    specialist_nodes = {
        "data_understanding",
        "data_processing",
        "analytics",
        "prediction",
        "visualization",
        "research",
    }

    # Insert reporting once after specialist execution.
    if (
        current_agent != "reporting"
        and next_node == "response"
        and any(
            node in execution_plan
            for node in specialist_nodes
        )
    ):
        return "reporting"

    return next_node
