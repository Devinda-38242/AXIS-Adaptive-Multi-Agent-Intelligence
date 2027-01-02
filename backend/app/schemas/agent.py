from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.workflow import WorkflowStatus

AgentNodeCategory = Literal[
    "specialist",
    "orchestration",
    "infrastructure",
    "workflow_control",
]


class AgentPerformance(BaseModel):
    execution_count: int = Field(ge=0)
    successful_executions: int = Field(ge=0)
    failed_executions: int = Field(ge=0)
    measured_duration_count: int = Field(ge=0)
    average_duration_ms: float | None = Field(default=None, ge=0.0)
    median_duration_ms: float | None = Field(default=None, ge=0.0)
    minimum_duration_ms: float | None = Field(default=None, ge=0.0)
    maximum_duration_ms: float | None = Field(default=None, ge=0.0)


class AgentExecutionActivity(BaseModel):
    event_id: str
    agent_id: str
    agent_name: str
    workflow_id: str
    workflow_status: WorkflowStatus
    outcome: Literal["COMPLETED", "FAILED"]
    started_at: datetime
    completed_at: datetime
    duration_ms: float = Field(ge=0.0)


class SpecialistAgentInfo(BaseModel):
    id: str
    name: str
    responsibility: str
    capabilities: list[str]
    registration_status: Literal["registered", "not_registered"]
    availability_status: Literal["unknown"] = "unknown"
    current_execution_status: Literal["unknown"] = "unknown"
    evaluation_status: Literal["not_measured"] = "not_measured"
    performance: AgentPerformance
    recent_executions: list[AgentExecutionActivity]


class AgentCentreOverview(BaseModel):
    registered_specialist_agents: int = Field(ge=0)
    available_agents: int | None = Field(default=None, ge=0)
    currently_executing_agents: int | None = Field(default=None, ge=0)
    completed_agent_executions: int = Field(ge=0)
    failed_agent_executions: int = Field(ge=0)
    total_agent_executions: int = Field(ge=0)
    metrics_window_days: int = Field(ge=1)


class AgentGraphNode(BaseModel):
    id: str
    label: str
    category: AgentNodeCategory
    registered: bool


class AgentGraphEdge(BaseModel):
    source: str
    target: str


class AgentGraph(BaseModel):
    nodes: list[AgentGraphNode]
    edges: list[AgentGraphEdge]


class AgentCentreResponse(BaseModel):
    overview: AgentCentreOverview
    agents: list[SpecialistAgentInfo]
    graph: AgentGraph
    recent_executions: list[AgentExecutionActivity]
    availability_note: str
    evaluation_note: str
