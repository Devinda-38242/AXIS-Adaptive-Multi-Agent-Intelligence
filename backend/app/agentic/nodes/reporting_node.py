
from app.agentic.agents.reporting import ReportingAgent


async def reporting_node(state: dict) -> dict:
    """
    Generate an integrated report from specialist results
    and retrieved internal document evidence.
    """

    agent_results = {
        "user_request": state.get("user_request", ""),
        "data_understanding": state.get(
            "data_understanding_result"
        ),
        "data_processing": state.get(
            "data_processing_result"
        ),
        "analytics": state.get("analytics_result"),
        "prediction": state.get("prediction_result"),
        "visualization": state.get("visualization_result"),
        "research": state.get("research_result"),
        "retrieved_context": state.get(
            "retrieved_context", ""
        ),
        "retrieved_documents": state.get(
            "retrieved_documents", []
        ),
    }

    reporting_agent = ReportingAgent()

    reporting_result = await reporting_agent.generate_report(
        agent_results
    )

    return {
        "reporting_result": reporting_result,
        "current_agent": "reporting",
        "execution_trace": ["reporting"],
    }
