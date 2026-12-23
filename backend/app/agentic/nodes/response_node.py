
from typing import Any

from app.agentic.state import AxisWorkflowState
from app.services.llm import get_llm_service


async def response_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Generate the final user-facing response."""

    existing_response = state.get("final_response", "")

    # Use an existing response when no specialist work was requested.
    if state.get("execution_plan") == ["response"] and existing_response:
        return {
            "final_response": existing_response,
            "current_agent": "response",
            "workflow_status": "completed",
            "execution_trace": ["response"],
        }

    agent_results = {
        "data_understanding": state.get("data_understanding_result"),
        "data_processing": state.get("data_processing_result"),
        "analytics": state.get("analytics_result"),
        "prediction": state.get("prediction_result"),
        "visualization": state.get("visualization_result"),
        "research": state.get("research_result"),
    }

    # Exclude large or non-serialisable objects.
    available_results = {
        name: str(result)[:5000]
        for name, result in agent_results.items()
        if result is not None
    }

    prompt = f"""
You are AXIS, an adaptive multi-agent intelligence assistant.

User request:
{state["user_request"]}

Specialist agent results:
{available_results}

Provide a clear and useful response based on the available results.

Rules:
- Do not invent results or statistics.
- Clearly mention when an operation failed or produced incomplete results.
- Do not claim that an operation was completed unless results support it.
- Explain important findings in understandable language.
"""

    llm = get_llm_service()
    response = await llm.generate_text(prompt)

    return {
        "final_response": response,
        "current_agent": "response",
        "workflow_status": "completed",
        "execution_trace": ["response"],
    }
