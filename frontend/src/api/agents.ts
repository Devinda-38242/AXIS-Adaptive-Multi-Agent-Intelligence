import { ApiError, apiClient, requireObject } from "./client";
import type {
  AgentNodeCategory,
  AgentCentreResponse,
  AgentExecutionActivity,
  AgentGraphNode,
  AgentPerformance,
  SpecialistAgentInfo,
} from "../types/agent";
import type { WorkflowStatus } from "../types/workflow";

const workflowStatuses: WorkflowStatus[] = [
  "PENDING",
  "RUNNING",
  "RETRYING",
  "INTERRUPTED",
  "COMPLETED",
  "FAILED",
];

function parseActivity(input: unknown): AgentExecutionActivity {
  const value = requireObject(input, "agent execution");
  if (
    typeof value.event_id !== "string"
    || typeof value.agent_id !== "string"
    || typeof value.agent_name !== "string"
    || typeof value.workflow_id !== "string"
    || !workflowStatuses.includes(value.workflow_status as WorkflowStatus)
    || (value.outcome !== "COMPLETED" && value.outcome !== "FAILED")
    || typeof value.started_at !== "string"
    || typeof value.completed_at !== "string"
    || typeof value.duration_ms !== "number"
    || value.duration_ms < 0
  ) {
    throw new ApiError("The AXIS API returned an invalid agent execution record.");
  }
  return value as unknown as AgentExecutionActivity;
}

function parsePerformance(input: unknown): AgentPerformance {
  const value = requireObject(input, "agent performance");
  const counts = [
    value.execution_count,
    value.successful_executions,
    value.failed_executions,
    value.measured_duration_count,
  ];
  const durations = [
    value.average_duration_ms,
    value.median_duration_ms,
    value.minimum_duration_ms,
    value.maximum_duration_ms,
  ];
  if (
    counts.some((count) => typeof count !== "number" || count < 0)
    || durations.some((duration) => duration !== null && (typeof duration !== "number" || duration < 0))
  ) {
    throw new ApiError("The AXIS API returned invalid agent performance metrics.");
  }
  return value as unknown as AgentPerformance;
}

function parseAgent(input: unknown): SpecialistAgentInfo {
  const value = requireObject(input, "specialist agent");
  if (
    typeof value.id !== "string"
    || typeof value.name !== "string"
    || typeof value.responsibility !== "string"
    || !Array.isArray(value.capabilities)
    || !value.capabilities.every((capability) => typeof capability === "string")
    || (value.registration_status !== "registered" && value.registration_status !== "not_registered")
    || value.availability_status !== "unknown"
    || value.current_execution_status !== "unknown"
    || value.evaluation_status !== "not_measured"
    || !Array.isArray(value.recent_executions)
  ) {
    throw new ApiError("The AXIS API returned an invalid specialist agent.");
  }
  return {
    ...value,
    performance: parsePerformance(value.performance),
    recent_executions: value.recent_executions.map(parseActivity),
  } as SpecialistAgentInfo;
}

function parseGraphNode(input: unknown): AgentGraphNode {
  const value = requireObject(input, "agent graph node");
  const category = value.category;
  if (
    typeof value.id !== "string"
    || typeof value.label !== "string"
    || (
      category !== "specialist"
      && category !== "orchestration"
      && category !== "infrastructure"
      && category !== "workflow_control"
    )
    || typeof value.registered !== "boolean"
  ) {
    throw new ApiError("The AXIS API returned an invalid agent graph node.");
  }
  return {
    id: value.id,
    label: value.label,
    category: category as AgentNodeCategory,
    registered: value.registered,
  };
}

export async function getAgentCentre(signal?: AbortSignal): Promise<AgentCentreResponse> {
  const { data } = await apiClient.get<unknown>("/api/v1/agents", { signal });
  const value = requireObject(data, "Agent Centre");
  const overview = requireObject(value.overview, "Agent Centre overview");
  const graph = requireObject(value.graph, "agent graph");
  if (
    typeof overview.registered_specialist_agents !== "number"
    || (overview.available_agents !== null && typeof overview.available_agents !== "number")
    || (overview.currently_executing_agents !== null && typeof overview.currently_executing_agents !== "number")
    || typeof overview.completed_agent_executions !== "number"
    || typeof overview.failed_agent_executions !== "number"
    || typeof overview.total_agent_executions !== "number"
    || typeof overview.metrics_window_days !== "number"
    || !Array.isArray(value.agents)
    || !Array.isArray(graph.nodes)
    || !Array.isArray(graph.edges)
    || !Array.isArray(value.recent_executions)
    || typeof value.availability_note !== "string"
    || typeof value.evaluation_note !== "string"
  ) {
    throw new ApiError("The AXIS API returned an incomplete Agent Centre response.");
  }
  return {
    overview: overview as unknown as AgentCentreResponse["overview"],
    agents: value.agents.map(parseAgent),
    graph: {
      nodes: graph.nodes.map(parseGraphNode),
      edges: graph.edges.map((input) => {
        const edge = requireObject(input, "agent graph edge");
        if (typeof edge.source !== "string" || typeof edge.target !== "string") {
          throw new ApiError("The AXIS API returned an invalid agent graph edge.");
        }
        return { source: edge.source, target: edge.target };
      }),
    },
    recent_executions: value.recent_executions.map(parseActivity),
    availability_note: value.availability_note,
    evaluation_note: value.evaluation_note,
  };
}
