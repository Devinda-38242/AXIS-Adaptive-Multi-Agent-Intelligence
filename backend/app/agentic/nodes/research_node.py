
from typing import Any

from app.agentic.agents.research import ResearchAgent
from app.agentic.state import AxisWorkflowState


async def research_node(
    state: AxisWorkflowState,
) -> dict[str, Any]:
    """Execute the Research Agent within LangGraph."""

    research_query = state.get("research_query")

    if not research_query or not research_query.strip():
        raise ValueError(
            "Research requires a non-empty research query."
        )

    research_options = state.get("research_options", {})

    limit = research_options.get("limit", 10)
    providers = research_options.get("providers")

    agent = ResearchAgent()

    result = await agent.research_topic(
        query=research_query,
        limit=limit,
        providers=providers,
        retrieved_context=state.get("retrieved_context", ""),
        retrieved_documents=state.get("retrieved_documents", []),
    )

    return {
        "research_result": result,
        "current_agent": "research",
        "execution_trace": ["research"],
    }
