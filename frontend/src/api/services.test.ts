import axios, { AxiosError } from "axios";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, apiClient } from "./client";
import { sendChatMessage } from "./chat";
import { fetchBackendHealth } from "./health";
import { fetchCsrfToken, getCurrentUser, loginAccount, logoutAccount, registerAccount } from "./auth";
import { getWorkflowDetails, getWorkflowStatus, listWorkflows, resumeWorkflow } from "./workflows";
import { createDatasetAnalysis, deleteDataset, getDatasetAnalyses, getDatasetAnalysis, getDatasetAnalysisSummary, getDatasetPreview, listDatasets, resumeDatasetAnalysis, uploadDataset } from "./datasets";
import { deleteConversation } from "./conversations";
import { API_TIMEOUT_MS } from "../config/api";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("shared API client", () => {
  it("uses the centralized timeout and JSON headers", () => {
    expect(apiClient.defaults.timeout).toBe(API_TIMEOUT_MS);
    expect(apiClient.defaults.headers.Accept).toBe("application/json");
    expect(apiClient.defaults.headers["Content-Type"]).toBe("application/json");
  });

  it("normalizes HTTP errors without exposing backend details", async () => {
    const adapter = vi.fn(async (config) => {
      const response = {
        status: 503,
        statusText: "Service Unavailable",
        headers: {},
        config,
        data: { detail: "private database credentials" },
      };
      throw new AxiosError("Request failed", "ERR_BAD_RESPONSE", config, {}, response);
    });

    await expect(apiClient.get("/health", { adapter })).rejects.toMatchObject({
      name: "ApiError",
      status: 503,
      message: "The AXIS service is temporarily unavailable. Try again later.",
    });
  });

  it("keeps cancellation as cancellation", async () => {
    const controller = new AbortController();
    controller.abort();
    await expect(apiClient.get("/health", { signal: controller.signal })).rejects.toSatisfy(
      (error: unknown) => axios.isCancel(error),
    );
  });

  it("signals protected-route consumers when an authenticated request expires", async () => {
    const dispatchEvent = vi.fn();
    vi.stubGlobal("window", { dispatchEvent });
    const adapter = vi.fn(async (config) => {
      const response = { status: 401, statusText: "Unauthorized", headers: {}, config, data: { detail: "private" } };
      throw new AxiosError("Request failed", "ERR_BAD_REQUEST", config, {}, response);
    });
    await expect(apiClient.get("/api/v1/workflows", { adapter })).rejects.toMatchObject({
      status: 401,
      message: "Your AXIS session has expired. Sign in again.",
    });
    expect(dispatchEvent).toHaveBeenCalledWith(expect.objectContaining({ type: "axis-session-expired" }));
  });
});

describe("conversation deletion API", () => {
  it("sends the owned conversation ID and CSRF token to the delete endpoint", async () => {
    const remove = vi.spyOn(apiClient, "delete").mockResolvedValue({ data: undefined });

    await deleteConversation("conversation-1/encoded", "csrf-token");

    expect(remove).toHaveBeenCalledWith(
      "/api/v1/conversations/conversation-1%2Fencoded",
      { headers: { "X-CSRF-Token": "csrf-token" } },
    );
  });

  it("preserves normalized API failures", async () => {
    const error = new ApiError("The requested AXIS resource was not found.", 404);
    vi.spyOn(apiClient, "delete").mockRejectedValue(error);

    await expect(deleteConversation("conversation-1", "csrf-token")).rejects.toBe(error);
  });
});

describe("health service", () => {
  it("returns the actual healthy API payload", async () => {
    vi.spyOn(apiClient, "get").mockResolvedValue({
      data: { status: "healthy", application: "AXIS", environment: "development" },
    });
    await expect(fetchBackendHealth()).resolves.toEqual({
      status: "healthy",
      application: "AXIS",
      environment: "development",
    });
  });

  it("rejects malformed health payloads", async () => {
    vi.spyOn(apiClient, "get").mockResolvedValue({ data: { status: "healthy" } });
    await expect(fetchBackendHealth()).rejects.toBeInstanceOf(ApiError);
  });
});

describe("authentication services", () => {
  it("obtains CSRF material and restores the server session profile", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValueOnce({ data: { csrf_token: "signed-csrf" } }).mockResolvedValueOnce({
      data: { id: "user-1", email: "ada@example.com", full_name: "Ada", created_at: "2026-01-01T00:00:00Z" },
    });
    await expect(fetchCsrfToken()).resolves.toBe("signed-csrf");
    await expect(getCurrentUser()).resolves.toMatchObject({ id: "user-1", email: "ada@example.com" });
    expect(get).toHaveBeenNthCalledWith(1, "/api/v1/auth/csrf");
    expect(get).toHaveBeenNthCalledWith(2, "/api/v1/auth/me");
  });

  it("sends account mutations with CSRF headers and never persists credentials client side", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({ data: { id: "user-1", email: "ada@example.com", full_name: "Ada", created_at: "2026-01-01T00:00:00Z" } });
    const credentials = { email: "ada@example.com", password: "a sufficiently long password" };
    await registerAccount({ ...credentials, full_name: "Ada" }, "csrf");
    await loginAccount(credentials, "csrf");
    await logoutAccount("csrf");
    expect(post).toHaveBeenNthCalledWith(1, "/api/v1/auth/register", { ...credentials, full_name: "Ada" }, expect.objectContaining({ headers: { "X-CSRF-Token": "csrf" } }));
    expect(post).toHaveBeenNthCalledWith(2, "/api/v1/auth/login", credentials, expect.objectContaining({ headers: { "X-CSRF-Token": "csrf" } }));
    expect(post).toHaveBeenNthCalledWith(3, "/api/v1/auth/logout", undefined, expect.objectContaining({ headers: { "X-CSRF-Token": "csrf" } }));
  });
});

describe("chat service", () => {
  it("sends the message and optional session without trusting a client user ID", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({
      data: {
        response: "Real response", model: "gemini-3.5-flash", status: "success",
        session_id: "session-1", user_id: "user-1", workflow_id: "workflow-1",
        thread_id: "thread-1", workflow_status: "COMPLETED",
      },
    });
    const result = await sendChatMessage({ message: "Analyze this", session_id: "session-1" }, "csrf-token");
    expect(post).toHaveBeenCalledWith("/api/v1/chat", {
      message: "Analyze this", session_id: "session-1",
    }, expect.objectContaining({ headers: { "X-CSRF-Token": "csrf-token" } }));
    expect(result.response).toBe("Real response");
    expect(result.workflow_id).toBe("workflow-1");
  });

  it("includes an explicitly selected existing dataset ID in the chat request", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({
      data: {
        response: "Dataset analyzed", model: "gemini-3.5-flash", status: "success",
        session_id: "session-1", user_id: "user-1", workflow_id: "workflow-1",
        thread_id: "thread-1", workflow_status: "COMPLETED",
      },
    });

    await sendChatMessage(
      { message: "Analyze this", session_id: "session-1", dataset_id: "dataset-1" },
      "csrf-token",
    );

    expect(post).toHaveBeenCalledWith(
      "/api/v1/chat",
      { message: "Analyze this", session_id: "session-1", dataset_id: "dataset-1" },
      expect.objectContaining({ headers: { "X-CSRF-Token": "csrf-token" } }),
    );
  });

  it("rejects an empty assistant response", async () => {
    vi.spyOn(apiClient, "post").mockResolvedValue({
      data: { response: " ", model: "m", status: "success", session_id: "s", user_id: "u" },
    });
    await expect(sendChatMessage({ message: "Hello" }, "csrf-token")).rejects.toBeInstanceOf(ApiError);
  });
});

describe("workflow services", () => {
  it("lists authenticated workflow records with server-side pagination and filters", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ data: {
      items: [{ workflow_id: "wf-1", thread_id: "thread-1", status: "FAILED", current_stage: "analytics", failed_node: "analytics", retry_count: 1, max_retries: 3, recovery_attempts: 0, resumable: false, last_error_type: "RuntimeError", created_at: "2026-01-01T00:00:00Z", updated_at: "2026-01-01T00:00:01Z", started_at: "2026-01-01T00:00:00Z", completed_at: "2026-01-01T00:00:01Z", duration_ms: 1000 }],
      total: 1, offset: 0, limit: 20, status_counts: [{ status: "FAILED", count: 1 }],
    } });
    const result = await listWorkflows({ status: "FAILED", search: "analytics" });
    expect(get).toHaveBeenCalledWith("/api/v1/workflows", expect.objectContaining({ params: { offset: 0, limit: 20, status: "FAILED", search: "analytics" } }));
    expect(result.items[0].workflow_id).toBe("wf-1");
    expect(result.status_counts[0].count).toBe(1);
  });

  it("uses authenticated session for status and detail reads", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({
      data: {
        workflow_id: "workflow/1", thread_id: "thread-1", user_id: "owner-1",
        status: "INTERRUPTED", current_stage: "research", failed_node: "research",
        retry_count: 1, max_retries: 3, recovery_attempts: 1, resumable: true,
      },
    });
    await getWorkflowStatus("workflow/1");
    expect(get).toHaveBeenLastCalledWith(
      "/api/v1/workflows/workflow%2F1/status",
      expect.objectContaining({ signal: undefined }),
    );

    get.mockResolvedValue({
      data: {
        workflow_id: "workflow/1", thread_id: "thread-1", user_id: "owner-1",
        status: "INTERRUPTED", current_stage: "research", failed_node: "research",
        retry_count: 1, max_retries: 3, recovery_attempts: 1, resumable: true,
        execution_history: [],
      },
    });
    await getWorkflowDetails("workflow/1");
    expect(get).toHaveBeenLastCalledWith(
      "/api/v1/workflows/workflow%2F1",
      expect.objectContaining({ signal: undefined }),
    );
  });

  it("posts only the backend resume contract", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({
      data: {
        workflow_id: "workflow-1", thread_id: "thread-1", user_id: "owner-1",
        status: "COMPLETED", current_stage: "response", recovery_attempts: 2,
        response: "Recovered", message: "Workflow resumed.",
      },
    });
    await resumeWorkflow("workflow-1", "csrf-token");
    expect(post).toHaveBeenCalledWith(
      "/api/v1/workflows/workflow-1/resume",
      undefined,
      expect.objectContaining({ headers: { "X-CSRF-Token": "csrf-token" } }),
    );
  });
});

describe("dataset services", () => {
  it("lists owned datasets with pagination and filters", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ data: {
      items: [{ id: "dataset-1", name: "retail.csv", file_format: "csv", size_bytes: 120, row_count: 3, column_count: 2, processing_status: "ready", created_at: "2026-01-01T00:00:00Z", latest_analysis_id: null, latest_analysis_status: null }],
      total: 1, offset: 20, limit: 20,
    } });
    const result = await listDatasets({ offset: 20, limit: 20, search: "retail", fileFormat: "csv" });
    expect(get).toHaveBeenCalledWith("/api/v1/datasets", expect.objectContaining({ params: { offset: 20, limit: 20, search: "retail", file_format: "csv" } }));
    expect(result.items[0].id).toBe("dataset-1");
  });

  it("uploads files with the CSRF token and parses the real response", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({ data: {
      id: "dataset-1", name: "retail.csv", file_format: "csv", size_bytes: 120,
      row_count: 3, column_count: 2, processing_status: "ready", created_at: "2026-01-01T00:00:00Z",
      latest_analysis_id: null, latest_analysis_status: null,
    } });
    const file = new File(["region,sales\nWest,10"], "retail.csv", { type: "text/csv" });
    const result = await uploadDataset(file, "csrf-token");
    expect(result.id).toBe("dataset-1");
    expect(post).toHaveBeenCalledWith("/api/v1/datasets", expect.any(FormData), expect.objectContaining({ headers: { "X-CSRF-Token": "csrf-token", "Content-Type": "multipart/form-data" } }));
  });

  it("requests a bounded preview and sends CSRF material for deletion", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ data: {
      dataset_id: "dataset-1", columns: [{ name: "sales", data_type: "int64" }],
      rows: [{ sales: 10 }], total_rows: 1, offset: 0, limit: 25,
    } });
    await expect(getDatasetPreview("dataset-1", 0, 25)).resolves.toMatchObject({ total_rows: 1 });
    expect(get).toHaveBeenCalledWith("/api/v1/datasets/dataset-1/preview", expect.objectContaining({ params: { offset: 0, limit: 25 } }));
    const remove = vi.spyOn(apiClient, "delete").mockResolvedValue({ data: { dataset_id: "dataset-1", deleted: true } });
    await deleteDataset("dataset-1", "csrf-token");
    expect(remove).toHaveBeenCalledWith("/api/v1/datasets/dataset-1", { headers: { "X-CSRF-Token": "csrf-token" } });
  });

  it("normalizes upload failures through the shared API interceptor", async () => {
    const error = new ApiError("The AXIS service is temporarily unavailable. Try again later.", 503);
    vi.spyOn(apiClient, "post").mockRejectedValue(error);
    const file = new File(["a,b\n1,2"], "data.csv", { type: "text/csv" });
    await expect(uploadDataset(file, "csrf-token")).rejects.toMatchObject({ name: "ApiError", status: 503, message: error.message });
  });

  it("starts deterministic analysis with CSRF and parses its pending state", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({ data: {
      id: "analysis-1", dataset_id: "dataset-1", workflow_id: "workflow-1",
      status: "PENDING", execution_mode: "deterministic", result: null,
      error_message: null, created_at: "2026-01-01T00:00:00Z", started_at: null, completed_at: null,
    } });
    const run = await createDatasetAnalysis("dataset/1", "csrf-token");
    expect(post).toHaveBeenCalledWith(
      "/api/v1/datasets/dataset%2F1/analyses",
      { execution_mode: "deterministic" },
      expect.objectContaining({ headers: { "X-CSRF-Token": "csrf-token" } }),
    );
    expect(run.status).toBe("PENDING");
  });

  it("loads saved analysis history and individual completed results", async () => {
    const run = {
      id: "analysis-1", dataset_id: "dataset-1", workflow_id: "workflow-1",
      status: "COMPLETED", execution_mode: "deterministic", result: { dataset_type: "general_tabular" },
      error_message: null, created_at: "2026-01-01T00:00:00Z", started_at: "2026-01-01T00:00:01Z",
      completed_at: "2026-01-01T00:00:02Z",
    };
    const get = vi.spyOn(apiClient, "get").mockResolvedValueOnce({
      data: { items: [run], total: 1, offset: 0, limit: 20 },
    }).mockResolvedValueOnce({ data: run });
    await expect(getDatasetAnalyses("dataset-1")).resolves.toMatchObject({ total: 1, items: [{ status: "COMPLETED" }] });
    await expect(getDatasetAnalysis("analysis-1")).resolves.toMatchObject({ result: { dataset_type: "general_tabular" } });
    expect(get).toHaveBeenNthCalledWith(1, "/api/v1/datasets/dataset-1/analyses", expect.objectContaining({ params: { offset: 0, limit: 20 } }));
    expect(get).toHaveBeenNthCalledWith(2, "/api/v1/dataset-analyses/analysis-1", expect.objectContaining({ signal: undefined }));
  });

  it("loads the authenticated completed-analysis aggregate", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({
      data: { completed_total: 7 },
    });

    await expect(getDatasetAnalysisSummary()).resolves.toEqual({ completed_total: 7 });
    expect(get).toHaveBeenCalledWith(
      "/api/v1/dataset-analyses/summary",
      { signal: undefined },
    );
  });

  it("resumes an interrupted analysis through the protected endpoint", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({ data: {
      id: "analysis-1", dataset_id: "dataset-1", workflow_id: "workflow-1",
      status: "COMPLETED", execution_mode: "deterministic", result: { dataset_type: "inventory" },
      error_message: null, created_at: "2026-01-01T00:00:00Z", started_at: "2026-01-01T00:00:01Z",
      completed_at: "2026-01-01T00:00:02Z",
    } });
    await resumeDatasetAnalysis("analysis-1", "csrf-token");
    expect(post).toHaveBeenCalledWith(
      "/api/v1/dataset-analyses/analysis-1/resume",
      undefined,
      expect.objectContaining({ headers: { "X-CSRF-Token": "csrf-token" } }),
    );
  });
});
