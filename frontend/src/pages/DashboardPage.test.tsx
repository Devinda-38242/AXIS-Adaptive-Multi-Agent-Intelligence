import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import type { BackendHealth } from "../api/health";
import type { DatasetListResponse } from "../types/dataset";
import type { WorkflowListResponse } from "../types/workflow";

const dashboardHooks = vi.hoisted(() => ({
  useDatasets: vi.fn(),
  useDatasetAnalysisSummary: vi.fn(),
  useWorkflows: vi.fn(),
  useResumeWorkflow: vi.fn(),
}));

vi.mock("../hooks/useDatasets", () => dashboardHooks);
vi.mock("../hooks/useWorkflow", () => dashboardHooks);
vi.mock("../auth/authContext", () => ({ useAuth: () => ({ csrfToken: "test-csrf" }) }));
vi.mock("@tanstack/react-query", () => ({ useQueryClient: () => ({ invalidateQueries: vi.fn() }) }));
vi.mock("../components/dashboard/AgentEcosystem", () => ({
  default: () => createElement("div", null, "Registered agent graph"),
}));

import DashboardPage from "./DashboardPage";

const health: BackendHealth = {
  state: "connected",
  status: "healthy",
  application: "AXIS",
  environment: "test",
  checkedAt: "2026-01-01T00:00:00Z",
};

const emptyDatasets: DatasetListResponse = {
  items: [],
  total: 0,
  offset: 0,
  limit: 5,
};

const emptyWorkflows: WorkflowListResponse = {
  items: [],
  total: 0,
  offset: 0,
  limit: 5,
  status_counts: ["PENDING", "RUNNING", "RETRYING", "INTERRUPTED", "COMPLETED", "FAILED"].map((status) => ({
    status: status as WorkflowListResponse["status_counts"][number]["status"],
    count: 0,
  })),
};

function renderPage() {
  return renderToStaticMarkup(
    createElement(MemoryRouter, null, createElement(DashboardPage, { health })),
  );
}

describe("Overview dashboard", () => {
  beforeEach(() => {
    dashboardHooks.useDatasets.mockReturnValue({
      isPending: true,
      isError: false,
      data: undefined,
      error: null,
    });
    dashboardHooks.useDatasetAnalysisSummary.mockReturnValue({
      isPending: true,
      isError: false,
      data: undefined,
      error: null,
    });
    dashboardHooks.useWorkflows.mockReturnValue({
      isPending: true,
      isError: false,
      data: undefined,
      error: null,
    });
    dashboardHooks.useResumeWorkflow.mockReturnValue({
      isPending: false,
      isError: false,
      isSuccess: false,
      mutate: vi.fn(),
      data: undefined,
      error: null,
    });
  });

  it("uses real dataset, analysis and workflow API data for the overview", () => {
    const datasets: DatasetListResponse = {
      ...emptyDatasets,
      total: 3,
      items: [{
        id: "dataset-1",
        name: "sales.csv",
        file_format: "csv",
        size_bytes: 64,
        row_count: 12,
        column_count: 3,
        processing_status: "ready",
        created_at: "2026-01-02T00:00:00Z",
        latest_analysis_id: "analysis-1",
        latest_analysis_status: "COMPLETED",
      }],
    };
    const workflows: WorkflowListResponse = {
      ...emptyWorkflows,
      total: 4,
      items: [{
        workflow_id: "wf-dashboard",
        thread_id: "thread-1",
        status: "INTERRUPTED",
        execution_type: "Dataset Intelligence",
        current_stage: "analytics",
        failed_node: "analytics",
        retry_count: 1,
        max_retries: 3,
        recovery_attempts: 0,
        resumable: true,
        last_error_type: "RuntimeError",
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-03T00:00:00Z",
        started_at: "2026-01-01T00:00:01Z",
        completed_at: null,
        duration_ms: 1000,
      }],
      status_counts: [
        { status: "PENDING", count: 0 },
        { status: "RUNNING", count: 1 },
        { status: "RETRYING", count: 1 },
        { status: "INTERRUPTED", count: 1 },
        { status: "COMPLETED", count: 5 },
        { status: "FAILED", count: 2 },
      ],
    };
    dashboardHooks.useDatasets.mockReturnValue({
      isPending: false, isError: false, data: datasets, error: null,
    });
    dashboardHooks.useDatasetAnalysisSummary.mockReturnValue({
      isPending: false, isError: false, data: { completed_total: 2 }, error: null,
    });
    dashboardHooks.useWorkflows.mockReturnValue({
      isPending: false, isError: false, data: workflows, error: null,
    });

    const html = renderPage();

    expect(html).toContain("API responding");
    expect(html).toContain("Uploaded datasets");
    expect(html).toContain(">3</strong>");
    expect(html).toContain(">2</strong>");
    expect(html).toContain(">5</strong>");
    expect(html).toContain("sales.csv");
    expect(html).toContain("Analysis complete");
    expect(html).toContain("Dataset Intelligence");
    expect(html).toContain("INTERRUPTED");
    expect(html).toContain("Recovery available");
    expect(html).toContain(">Resume</span>");
    expect(html).toContain('href="/workflows?workflow_id=wf-dashboard"');
  });

  it("shows loading, errors, and genuine empty activity states", () => {
    expect(renderPage()).toContain("Loading datasets");

    dashboardHooks.useDatasets.mockReturnValue({
      isPending: false,
      isError: true,
      data: undefined,
      error: new ApiError("Dataset catalogue unavailable.", 503),
    });
    dashboardHooks.useDatasetAnalysisSummary.mockReturnValue({
      isPending: false,
      isError: true,
      data: undefined,
      error: new ApiError("Analysis summary unavailable.", 503),
    });
    dashboardHooks.useWorkflows.mockReturnValue({
      isPending: false,
      isError: false,
      data: emptyWorkflows,
      error: null,
    });
    const errorHtml = renderPage();
    expect(errorHtml).toContain("Dataset catalogue unavailable.");
    expect(errorHtml).toContain("Analysis summary unavailable");
    expect(errorHtml).toContain("No workflow executions recorded yet.");

    dashboardHooks.useDatasets.mockReturnValue({
      isPending: false, isError: false, data: emptyDatasets, error: null,
    });
    dashboardHooks.useDatasetAnalysisSummary.mockReturnValue({
      isPending: false, isError: false, data: { completed_total: 0 }, error: null,
    });
    expect(renderPage()).toContain("No datasets uploaded yet.");
  });

  it("links quick actions to existing Dataset Centre, Workspace, and Workflow Studio routes", () => {
    const html = renderPage();
    expect(html).toContain('href="/data#upload"');
    expect(html).toContain('href="/data#catalogue"');
    expect(html).toContain('href="/workspace"');
    expect(html).toContain('href="/workflows"');
    expect(html).toContain("Analyse dataset");
  });
});
