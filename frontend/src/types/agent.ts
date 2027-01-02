import type { WorkflowStatus } from "./workflow";

export type AgentNodeCategory =
  | "specialist"
  | "orchestration"
  | "infrastructure"
  | "workflow_control";

export interface AgentPerformance {
  execution_count: number;
  successful_executions: number;
  failed_executions: number;
  measured_duration_count: number;
  average_duration_ms: number | null;
  median_duration_ms: number | null;
  minimum_duration_ms: number | null;
  maximum_duration_ms: number | null;
}

export interface AgentExecutionActivity {
  event_id: string;
  agent_id: string;
  agent_name: string;
  workflow_id: string;
  workflow_status: WorkflowStatus;
  outcome: "COMPLETED" | "FAILED";
  started_at: string;
  completed_at: string;
  duration_ms: number;
}

export interface SpecialistAgentInfo {
  id: string;
  name: string;
  responsibility: string;
  capabilities: string[];
  registration_status: "registered" | "not_registered";
  availability_status: "unknown";
  current_execution_status: "unknown";
  evaluation_status: "not_measured";
  performance: AgentPerformance;
  recent_executions: AgentExecutionActivity[];
}

export interface AgentCentreOverview {
  registered_specialist_agents: number;
  available_agents: number | null;
  currently_executing_agents: number | null;
  completed_agent_executions: number;
  failed_agent_executions: number;
  total_agent_executions: number;
  metrics_window_days: number;
}

export interface AgentGraphNode {
  id: string;
  label: string;
  category: AgentNodeCategory;
  registered: boolean;
}

export interface AgentGraphEdge {
  source: string;
  target: string;
}

export interface AgentCentreResponse {
  overview: AgentCentreOverview;
  agents: SpecialistAgentInfo[];
  graph: {
    nodes: AgentGraphNode[];
    edges: AgentGraphEdge[];
  };
  recent_executions: AgentExecutionActivity[];
  availability_note: string;
  evaluation_note: string;
}
