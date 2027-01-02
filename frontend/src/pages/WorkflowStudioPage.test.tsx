import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import type { WorkflowListResponse } from "../types/workflow";

const workflowHooks = vi.hoisted(() => ({
  useWorkflows: vi.fn(),
  useWorkflowStatus: vi.fn(),
  useWorkflowDetails: vi.fn(),
  useResumeWorkflow: vi.fn(),
}));

vi.mock("../hooks/useWorkflow", () => workflowHooks);
vi.mock("../auth/authContext", () => ({ useAuth: () => ({ csrfToken: "test-csrf" }) }));
vi.mock("@tanstack/react-query", () => ({ useQueryClient: () => ({ invalidateQueries: vi.fn() }) }));

import WorkflowStudioPage from "./WorkflowStudioPage";

const emptyList: WorkflowListResponse = {
  items: [], total: 0, offset: 0, limit: 20,
  status_counts: ["PENDING", "RUNNING", "RETRYING", "INTERRUPTED", "COMPLETED", "FAILED"].map((status) => ({ status: status as WorkflowListResponse["status_counts"][number]["status"], count: 0 })),
};

function renderPage(path = "/workflows") {
  return renderToStaticMarkup(createElement(MemoryRouter, { initialEntries: [path] }, createElement(WorkflowStudioPage)));
}

describe("Workflow Studio states", () => {
  beforeEach(() => {
    workflowHooks.useWorkflows.mockReturnValue({ isPending: true, isFetching: true, isError: false, data: undefined, error: null });
    workflowHooks.useWorkflowStatus.mockReturnValue({ isPending: false, isFetching: false, isError: false, data: undefined, error: null });
    workflowHooks.useWorkflowDetails.mockReturnValue({ isPending: false, isFetching: false, isError: false, data: undefined, error: null });
    workflowHooks.useResumeWorkflow.mockReturnValue({ isPending: false, isError: false, isSuccess: false, mutate: vi.fn(), data: undefined, error: null });
  });

  it("shows a loading state while workflows are being fetched", () => {
    expect(renderPage()).toContain("Loading workflow records");
  });

  it("shows a real empty state when the backend returns no workflows", () => {
    workflowHooks.useWorkflows.mockReturnValue({ isPending: false, isFetching: false, isError: false, data: emptyList, error: null });
    expect(renderPage()).toContain("No workflows recorded yet");
  });

  it("shows normalized backend errors", () => {
    workflowHooks.useWorkflows.mockReturnValue({ isPending: false, isFetching: false, isError: true, data: undefined, error: new ApiError("The AXIS service is temporarily unavailable. Try again later.", 503) });
    expect(renderPage()).toContain("The AXIS service is temporarily unavailable. Try again later.");
  });

  it("shows recovery availability only when the backend marks a workflow resumable", () => {
    const list: WorkflowListResponse = {
      ...emptyList, total: 1,
      items: [{
        workflow_id: "wf-1", thread_id: "thread-1", status: "INTERRUPTED", current_stage: "analytics",
        failed_node: "analytics", retry_count: 1, max_retries: 3, recovery_attempts: 0,
        resumable: true, last_error_type: "RuntimeError", created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:03Z", started_at: "2026-01-01T00:00:01Z", completed_at: null, duration_ms: 2000,
      }],
    };
    workflowHooks.useWorkflows.mockReturnValue({ isPending: false, isFetching: false, isError: false, data: list, error: null });
    const html = renderPage();
    expect(html).toContain("RECOVERY AVAILABLE");
    expect(html).toContain("INTERRUPTED");
  });

  it("loads the workflow selected by a dashboard deep link", () => {
    renderPage("/workflows?workflow_id=wf-dashboard");
    expect(workflowHooks.useWorkflowStatus).toHaveBeenCalledWith("wf-dashboard");
    expect(workflowHooks.useWorkflowDetails).toHaveBeenCalledWith("wf-dashboard");
  });
});
