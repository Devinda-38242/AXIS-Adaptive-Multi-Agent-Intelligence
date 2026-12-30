
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy

from app.agentic.nodes.analytics_node import analytics_node
from app.agentic.nodes.data_processing_node import (
    data_processing_node,
)
from app.agentic.nodes.data_understanding_node import (
    data_understanding_node,
)
from app.agentic.nodes.dataset_ingestion_node import (
    dataset_ingestion_node,
)
from app.agentic.nodes.orchestrator import (
    orchestrator_node,
    route_to_next_node,
)
from app.agentic.nodes.prediction_node import prediction_node
from app.agentic.nodes.rag_retrieval_node import (
    rag_retrieval_node,
)
from app.agentic.nodes.reporting_node import reporting_node
from app.agentic.nodes.research_node import research_node
from app.agentic.nodes.response_node import response_node
from app.agentic.nodes.visualization_node import (
    visualization_node,
)
from app.agentic.state import AxisWorkflowState
from app.services.monitoring.node_instrumentation import instrument_node


def build_axis_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    retry_policy: RetryPolicy | None = None,
):
    """Build and compile the complete AXIS LangGraph workflow."""

    workflow = StateGraph(AxisWorkflowState)
    node_kwargs = {"retry_policy": retry_policy} if retry_policy is not None else {}

    # Register dataset ingestion.
    workflow.add_node(
        "dataset_ingestion",
        instrument_node("dataset_ingestion", dataset_ingestion_node),
        **node_kwargs,
    )

    # Register orchestrator.
    workflow.add_node(
        "orchestrator",
        instrument_node("orchestrator", orchestrator_node),
        **node_kwargs,
    )

    # Register optional RAG retrieval.
    workflow.add_node(
        "rag_retrieval",
        instrument_node("rag_retrieval", rag_retrieval_node),
        **node_kwargs,
    )

    # Register specialist agents.
    workflow.add_node(
        "data_understanding",
        instrument_node("data_understanding", data_understanding_node),
        **node_kwargs,
    )
    workflow.add_node(
        "data_processing",
        instrument_node("data_processing", data_processing_node),
        **node_kwargs,
    )
    workflow.add_node(
        "analytics",
        instrument_node("analytics", analytics_node),
        **node_kwargs,
    )
    workflow.add_node(
        "prediction",
        instrument_node("prediction", prediction_node),
        **node_kwargs,
    )
    workflow.add_node(
        "visualization",
        instrument_node("visualization", visualization_node),
        **node_kwargs,
    )
    workflow.add_node(
        "research",
        instrument_node("research", research_node),
        **node_kwargs,
    )

    # Register reporting agent.
    workflow.add_node(
        "reporting",
        instrument_node("reporting", reporting_node),
        **node_kwargs,
    )

    # Register final response.
    workflow.add_node(
        "response",
        instrument_node("response", response_node),
        **node_kwargs,
    )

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

    return workflow.compile(checkpointer=checkpointer)
