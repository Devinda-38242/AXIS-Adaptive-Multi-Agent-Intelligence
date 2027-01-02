import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import type { AgentCentreResponse, SpecialistAgentInfo } from "../types/agent";

const agentHooks = vi.hoisted(() => ({
  useAgentCentre: vi.fn(),
}));

vi.mock("../hooks/useAgents", () => agentHooks);
vi.mock("../components/agents/AgentOrchestrationGraph", () => ({
  default: ({ graph }: { graph: AgentCentreResponse["graph"] }) =>
    createElement("div", { "data-testid": "agent-graph" }, `${graph.nodes.length} nodes, ${graph.edges.length} edges`),
}));

import AgentCentrePage from "./AgentCentrePage";

const agentSpecs = [
  ["data_understanding", "Data Understanding"],
  ["data_processing", "Data Processing"],
  ["analytics", "Analytics"],
  ["prediction", "Prediction"],
  ["visualization", "Visualization"],
  ["research", "Research"],
  ["reporting", "Reporting"],
];

const recentExecution = {
  event_id: "event-analytics",
  agent_id: "analytics",
  agent_name: "Analytics",
  workflow_id: "workflow-123",
  workflow_status: "COMPLETED" as const,
  outcome: "COMPLETED" as const,
  started_at: "2027-01-02T10:00:00Z",
  completed_at: "2027-01-02T10:00:00.015Z",
  duration_ms: 15,
};

function agentInfo(id: string, name: string): SpecialistAgentInfo {
  const isAnalytics = id === "analytics";
  return {
    id,
    name,
    responsibility: `${name} performs its implemented specialist responsibility.`,
    capabilities: [`${id}_operation(dataframe)`, "Validated inputs and structured output"],
    registration_status: "registered",
    availability_status: "unknown",
    current_execution_status: "unknown",
    evaluation_status: "not_measured",
    performance: {
      execution_count: isAnalytics ? 1 : 0,
      successful_executions: isAnalytics ? 1 : 0,
      failed_executions: 0,
      measured_duration_count: isAnalytics ? 1 : 0,
      average_duration_ms: isAnalytics ? 15 : null,
      median_duration_ms: isAnalytics ? 15 : null,
      minimum_duration_ms: isAnalytics ? 15 : null,
      maximum_duration_ms: isAnalytics ? 15 : null,
    },
    recent_executions: isAnalytics ? [recentExecution] : [],
  };
}

const agentCentre: AgentCentreResponse = {
  overview: {
    registered_specialist_agents: 7,
    available_agents: null,
    currently_executing_agents: null,
    completed_agent_executions: 1,
    failed_agent_executions: 0,
    total_agent_executions: 1,
    metrics_window_days: 30,
  },
  agents: agentSpecs.map(([id, name]) => agentInfo(id, name)),
  graph: {
    nodes: [
      { id: "orchestrator", label: "Orchestrator", category: "orchestration", registered: true },
      { id: "analytics", label: "Analytics", category: "specialist", registered: true },
    ],
    edges: [
      { source: "orchestrator", target: "analytics" },
    ],
  },
  recent_executions: [recentExecution],
  availability_note: "Agent availability is not exposed as a runtime health signal.",
  evaluation_note: "Evaluation results are not persisted by specialist agent.",
};

function renderPage() {
  return renderToStaticMarkup(
    createElement(MemoryRouter, null, createElement(AgentCentrePage)),
  );
}

describe("Agent Centre", () => {
  beforeEach(() => {
    agentHooks.useAgentCentre.mockReturnValue({
      isPending: true,
      isFetching: true,
      isError: false,
      data: undefined,
      error: null,
      refetch: vi.fn(),
    });
  });

  it("shows loading and normalized API error states", () => {
    expect(renderPage()).toContain("Loading registered agents");

    agentHooks.useAgentCentre.mockReturnValue({
      isPending: false,
      isFetching: false,
      isError: true,
      data: undefined,
      error: new ApiError("Agent execution records are unavailable.", 503),
      refetch: vi.fn(),
    });
    expect(renderPage()).toContain("Agent execution records are unavailable.");
  });

  it("renders the registered specialist directory and measured, owner-scoped activity", () => {
    agentHooks.useAgentCentre.mockReturnValue({
      isPending: false,
      isFetching: false,
      isError: false,
      data: agentCentre,
      error: null,
      refetch: vi.fn(),
    });

    const html = renderPage();

    for (const [, name] of agentSpecs) expect(html).toContain(name);
    expect(html).toContain("Registered specialists");
    expect(html).toContain(">7</strong>");
    expect(html).not.toContain("axis-status--online");
    expect(html).toContain("Availability unknown");
    expect(html).toContain("Current execution unknown");
    expect(html).toContain("Not yet measured");
    expect(html).toContain("data_understanding_operation(dataframe)");
    expect(html).toContain("15.0 ms");
    expect(html).toContain("2 nodes, 1 edges");
    expect(html).toContain("Recent execution history");
    expect(html).toContain('href="/workflows?workflow_id=workflow-123"');
  });

  it("shows measured absence instead of fabricated availability or evaluation scores", () => {
    agentHooks.useAgentCentre.mockReturnValue({
      isPending: false,
      isFetching: false,
      isError: false,
      data: {
        ...agentCentre,
        recent_executions: [],
        agents: agentCentre.agents.map((agent) => ({
          ...agent,
          recent_executions: [],
          performance: {
            execution_count: 0,
            successful_executions: 0,
            failed_executions: 0,
            measured_duration_count: 0,
            average_duration_ms: null,
            median_duration_ms: null,
            minimum_duration_ms: null,
            maximum_duration_ms: null,
          },
        })),
      },
      error: null,
      refetch: vi.fn(),
    });
    const html = renderPage();
    expect(html).toContain("No invocation records yet");
    expect(html).toContain("No recorded invocation");
    expect(html).toContain("Not yet measured");
    expect(html).not.toContain("Success rate");
    expect(html).not.toContain("Uptime");
  });
});
