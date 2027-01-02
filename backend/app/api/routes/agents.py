"""Authenticated specialist directory and owner-scoped execution telemetry."""

from datetime import UTC, datetime, timedelta
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import and_, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agentic.agent_registry import SPECIALIST_AGENT_IDS, SPECIALIST_AGENTS
from app.agentic.graph import build_axis_graph
from app.core.logging import get_logger
from app.db.models import User, WorkflowExecution, WorkflowNodeExecutionEvent
from app.db.session import get_db
from app.evaluation.execution_monitoring import aggregate_node_executions
from app.schemas.agent import (
    AgentCentreOverview,
    AgentCentreResponse,
    AgentExecutionActivity,
    AgentGraph,
    AgentGraphEdge,
    AgentGraphNode,
    AgentPerformance,
    SpecialistAgentInfo,
)
from app.schemas.workflow import WorkflowStatus
from app.security.auth import get_current_user

router = APIRouter()
logger = get_logger(__name__)
METRICS_WINDOW_DAYS = 30
RECENT_EXECUTION_LIMIT = 20
INFRASTRUCTURE_NODE_LABELS = {
    "__start__": ("Workflow Start", "workflow_control"),
    "__end__": ("Workflow End", "workflow_control"),
    "dataset_ingestion": ("Dataset Ingestion", "infrastructure"),
    "orchestrator": ("Orchestrator", "orchestration"),
    "rag_retrieval": ("RAG Retrieval", "infrastructure"),
    "response": ("Final Response", "infrastructure"),
}
AGENT_NAMES = {agent.id: agent.name for agent in SPECIALIST_AGENTS}


@lru_cache(maxsize=1)
def _compiled_graph_topology() -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    graph = build_axis_graph().get_graph()
    node_ids = tuple(graph.nodes)
    edges = tuple(sorted({(edge.source, edge.target) for edge in graph.edges}))
    return node_ids, edges


def _graph_response(registered_nodes: set[str]) -> AgentGraph:
    node_ids, edges = _compiled_graph_topology()
    nodes: list[AgentGraphNode] = []
    for node_id in node_ids:
        if node_id in AGENT_NAMES:
            nodes.append(
                AgentGraphNode(
                    id=node_id,
                    label=AGENT_NAMES[node_id],
                    category="specialist",
                    registered=node_id in registered_nodes,
                )
            )
        else:
            label, category = INFRASTRUCTURE_NODE_LABELS.get(
                node_id, (node_id.replace("_", " ").title(), "infrastructure")
            )
            nodes.append(
                AgentGraphNode(
                    id=node_id,
                    label=label,
                    category=category,
                    registered=node_id in registered_nodes,
                )
            )
    return AgentGraph(
        nodes=nodes,
        edges=[AgentGraphEdge(source=source, target=target) for source, target in edges],
    )


def _performance(aggregate, agent_id: str) -> AgentPerformance:
    summary = next(
        (item for item in aggregate.by_node if item.node_name == agent_id),
        None,
    )
    if summary is None:
        return AgentPerformance(
            execution_count=0,
            successful_executions=0,
            failed_executions=0,
            measured_duration_count=0,
        )
    return AgentPerformance(
        execution_count=summary.execution_count,
        successful_executions=summary.successful_executions,
        failed_executions=summary.failed_executions,
        measured_duration_count=summary.measured_duration_count,
        average_duration_ms=summary.average_duration_ms,
        median_duration_ms=summary.median_duration_ms,
        minimum_duration_ms=summary.minimum_duration_ms,
        maximum_duration_ms=summary.maximum_duration_ms,
    )


def _activity(row) -> AgentExecutionActivity:
    return AgentExecutionActivity(
        event_id=row.event_id,
        agent_id=row.node_name,
        agent_name=AGENT_NAMES[row.node_name],
        workflow_id=row.workflow_id,
        workflow_status=WorkflowStatus(row.workflow_status),
        outcome="COMPLETED" if row.status == "succeeded" else "FAILED",
        started_at=row.started_at,
        completed_at=row.completed_at,
        duration_ms=float(row.duration_ms),
    )


@router.get("/agents", response_model=AgentCentreResponse)
def get_agent_centre(
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> AgentCentreResponse:
    registered_nodes, _edges = _compiled_graph_topology()
    registered_node_set = set(registered_nodes)
    registered_agent_ids = {
        agent_id for agent_id in SPECIALIST_AGENT_IDS if agent_id in registered_node_set
    }
    window_start = datetime.now(UTC) - timedelta(days=METRICS_WINDOW_DAYS)
    event = WorkflowNodeExecutionEvent
    workflow = WorkflowExecution
    owner_join = or_(
        workflow.workflow_id == event.workflow_id,
        and_(event.workflow_id.is_(None), workflow.thread_id == event.thread_id),
    )

    try:
        rows = db.execute(
            select(
                event.event_id.label("event_id"),
                event.node_name.label("node_name"),
                event.status.label("status"),
                event.started_at.label("started_at"),
                event.completed_at.label("completed_at"),
                event.duration_ms.label("duration_ms"),
                workflow.workflow_id.label("workflow_id"),
                workflow.status.label("workflow_status"),
            )
            .join(workflow, owner_join)
            .where(
                workflow.user_id == user.id,
                event.node_name.in_(SPECIALIST_AGENT_IDS),
                event.status.in_(("succeeded", "failed")),
                event.created_at >= window_start,
            )
            .order_by(event.started_at.desc(), event.event_id.desc())
        ).all()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Agent Centre telemetry query failed (error_type=%s).",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503, detail="Agent execution records are unavailable."
        ) from exc

    records = [
        {
            "node_name": row.node_name,
            "status": row.status,
            "duration_ms": float(row.duration_ms),
        }
        for row in rows
    ]
    aggregate = aggregate_node_executions(records)
    by_agent = {
        agent_id: [_activity(row) for row in rows if row.node_name == agent_id]
        for agent_id in SPECIALIST_AGENT_IDS
    }
    recent_activities = [_activity(row) for row in rows[:RECENT_EXECUTION_LIMIT]]
    agent_infos = [
        SpecialistAgentInfo(
            id=agent.id,
            name=agent.name,
            responsibility=agent.responsibility,
            capabilities=list(agent.capabilities),
            registration_status=(
                "registered" if agent.id in registered_agent_ids else "not_registered"
            ),
            performance=_performance(aggregate, agent.id),
            recent_executions=by_agent[agent.id][:5],
        )
        for agent in SPECIALIST_AGENTS
    ]
    return AgentCentreResponse(
        overview=AgentCentreOverview(
            registered_specialist_agents=len(registered_agent_ids),
            available_agents=None,
            currently_executing_agents=None,
            completed_agent_executions=aggregate.successful_executions,
            failed_agent_executions=aggregate.failed_executions,
            total_agent_executions=aggregate.execution_count,
            metrics_window_days=METRICS_WINDOW_DAYS,
        ),
        agents=agent_infos,
        graph=_graph_response(registered_node_set),
        recent_executions=recent_activities,
        availability_note=(
            "Agent availability is not exposed as a runtime health signal."
        ),
        evaluation_note=(
            "Evaluation results are not persisted by specialist agent."
        ),
    )
