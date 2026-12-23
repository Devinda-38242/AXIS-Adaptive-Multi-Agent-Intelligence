
from typing import Any

from app.agentic.state import AxisWorkflowState
from app.services.llm import get_llm_service


async def response_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Generate the final user-facing response."""

    existing_response = state.get("final_response", "")

    # Handle direct responses without specialist execution.
    if state.get("execution_plan") == ["response"] and existing_response:
        return {
            "final_response": existing_response,
            "current_agent": "response",
            "workflow_status": "completed",
            "execution_trace": ["response"],
        }

    reporting_result = state.get("reporting_result")

    # Prefer the integrated report when available.
    if (
        isinstance(reporting_result, dict)
        and reporting_result.get("report_status") == "success"
        and reporting_result.get("report")
    ):
        return {
            "final_response": reporting_result["report"],
            "current_agent": "response",
            "workflow_status": "completed",
            "execution_trace": ["response"],
        }

    # Fall back to available specialist results if reporting fails.
    agent_results = {
        "data_understanding": state.get("data_understanding_result"),
        "data_processing": state.get("data_processing_result"),
        "analytics": state.get("analytics_result"),
        "prediction": state.get("prediction_result"),
        "research": state.get("research_result"),
    }

    # Use only safe visualization metadata.
    visualization_result = state.get("visualization_result")

    if isinstance(visualization_result, dict):
        agent_results["visualization"] = {
            "chart_count": visualization_result.get("chart_count"),
            "chart_errors": visualization_result.get("chart_errors"),
            "explanation": visualization_result.get("explanation"),
            "explanation_status": visualization_result.get(
                "explanation_status"
            ),
        }

    available_results = {
        name: str(result)[:5000]
        for name, result in agent_results.items()
        if result is not None
    }

    prompt = f"""
You are AXIS, an adaptive multi-agent intelligence assistant.

User request:
{state["user_request"]}

Reporting status:
{reporting_result.get("report_status", "unavailable")
 if isinstance(reporting_result, dict)
 else "unavailable"}

Reporting error:
{reporting_result.get("report_error")
 if isinstance(reporting_result, dict)
 else "No reporting result was supplied."}

Available specialist agent results:
{available_results}

Provide a clear and useful final response based only on the
available specialist results.

Rules:
- Do not invent results or statistics.
- Clearly mention when an operation failed or produced incomplete results.
- Do not claim that an operation was completed unless results support it.
- Explain important findings in understandable language.
- If reporting failed, acknowledge that a full integrated report
  could not be generated.
"""

    llm = get_llm_service()
    response = await llm.generate_text(prompt)

    return {
        "final_response": response,
        "current_agent": "response",
        "workflow_status": "completed",
        "execution_trace": ["response"],
    }
