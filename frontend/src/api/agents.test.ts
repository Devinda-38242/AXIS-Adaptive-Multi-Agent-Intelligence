import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, apiClient } from "./client";
import { getAgentCentre } from "./agents";

afterEach(() => vi.restoreAllMocks());

const response = {
  overview: {
    registered_specialist_agents: 7,
    available_agents: null,
    currently_executing_agents: null,
    completed_agent_executions: 0,
    failed_agent_executions: 0,
    total_agent_executions: 0,
    metrics_window_days: 30,
  },
  agents: [{
    id: "analytics",
    name: "Analytics",
    responsibility: "Computes statistical analysis.",
    capabilities: ["descriptive_statistics(dataframe)"],
    registration_status: "registered",
    availability_status: "unknown",
    current_execution_status: "unknown",
    evaluation_status: "not_measured",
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
    recent_executions: [],
  }],
  graph: {
    nodes: [{ id: "analytics", label: "Analytics", category: "specialist", registered: true }],
    edges: [{ source: "rag_retrieval", target: "analytics" }],
  },
  recent_executions: [],
  availability_note: "Not exposed.",
  evaluation_note: "Not persisted.",
};

describe("Agent Centre API", () => {
  it("loads and validates authenticated registry, graph, and performance data", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ data: response });
    const result = await getAgentCentre();
    expect(get).toHaveBeenCalledWith("/api/v1/agents", { signal: undefined });
    expect(result.agents[0].capabilities).toEqual(["descriptive_statistics(dataframe)"]);
    expect(result.overview.available_agents).toBeNull();
    expect(result.graph.edges[0]).toEqual({ source: "rag_retrieval", target: "analytics" });
  });

  it("rejects incomplete agent responses rather than inventing defaults", async () => {
    vi.spyOn(apiClient, "get").mockResolvedValue({
      data: { ...response, agents: [{ id: "analytics", name: "Analytics" }] },
    });
    await expect(getAgentCentre()).rejects.toBeInstanceOf(ApiError);
  });
});
