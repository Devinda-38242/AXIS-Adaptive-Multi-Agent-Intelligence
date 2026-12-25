
from langgraph.graph import END, StateGraph

from app.agentic.state import AxisWorkflowState

from app.agentic.nodes.dataset_ingestion_node import (
    dataset_ingestion_node,
)

from app.agentic.nodes.orchestrator import (
    orchestrator_node,
    route_to_next_node,
)

from app.agentic.nodes.rag_retrieval_node import (
    rag_retrieval_node,
)

from app.agentic.nodes.response_node import response_node

from app.agentic.nodes.data_understanding_node import (
    data_understanding_node,
)

from app.agentic.nodes.data_processing_node import (
    data_processing_node,
)

from app.agentic.nodes.analytics_node import analytics_node

from app.agentic.nodes.prediction_node import prediction_node

from app.agentic.nodes.visualization_node import (
    visualization_node,
)

from app.agentic.nodes.research_node import research_node

from app.agentic.nodes.reporting_node import reporting_node


def build_axis_graph():
    """Build and compile the complete AXIS LangGraph workflow."""

    workflow = StateGraph(AxisWorkflowState)

    # Register dataset ingestion.
    workflow.add_node(
        "dataset_ingestion",
        dataset_ingestion_node,
    )

    # Register orchestrator.
    workflow.add_node("orchestrator", orchestrator_node)

    # Register optional RAG retrieval.
    workflow.add_node(
        "rag_retrieval",
        rag_retrieval_node,
    )

    # Register specialist agents.
    workflow.add_node("data_understanding", data_understanding_node)
    workflow.add_node("data_processing", data_processing_node)
    workflow.add_node("analytics", analytics_node)
    workflow.add_node("prediction", prediction_node)
    workflow.add_node("visualization", visualization_node)
    workflow.add_node("research", research_node)

    # Register reporting agent.
    workflow.add_node("reporting", reporting_node)

    # Register final response.
    workflow.add_node("response", response_node)

    # Entry point.
    workflow.set_entry_point("dataset_ingestion")

    # Ingestion proceeds to the orchestrator.
    workflow.add_edge(
        "dataset_ingestion",
        "orchestrator",
    )

    # Orchestrator proceeds to optional RAG retrieval.
    workflow.add_edge(
        "orchestrator",
        "rag_retrieval",
    )

    destinations = {
        "data_understanding": "data_understanding",
        "data_processing": "data_processing",
        "analytics": "analytics",
        "prediction": "prediction",
        "visualization": "visualization",
        "research": "research",
        "reporting": "reporting",
        "response": "response",
    }

    # Route after retrieval using the original execution plan.
    workflow.add_conditional_edges(
        "rag_retrieval",
        route_to_next_node,
        destinations,
    )

    # Route between specialist agents and reporting.
    specialist_nodes = [
        "data_understanding",
        "data_processing",
        "analytics",
        "prediction",
        "visualization",
        "research",
    ]

    for node_name in specialist_nodes:
        workflow.add_conditional_edges(
            node_name,
            route_to_next_node,
            destinations,
        )

    # Reporting routes to final response.
    workflow.add_conditional_edges(
        "reporting",
        route_to_next_node,
        destinations,
    )

    # Final response ends the workflow.
    workflow.add_edge("response", END)

    return workflow.compile()
