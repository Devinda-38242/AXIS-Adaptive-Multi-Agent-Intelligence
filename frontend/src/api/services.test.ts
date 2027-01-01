import axios, { AxiosError } from "axios";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, apiClient } from "./client";
import { sendChatMessage } from "./chat";
import { fetchBackendHealth } from "./health";
import { fetchCsrfToken, getCurrentUser, loginAccount, logoutAccount, registerAccount } from "./auth";
import { getWorkflowDetails, getWorkflowStatus, resumeWorkflow } from "./workflows";
import { API_TIMEOUT_MS } from "../config/api";

afterEach(() => vi.restoreAllMocks());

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

  it("rejects an empty assistant response", async () => {
    vi.spyOn(apiClient, "post").mockResolvedValue({
      data: { response: " ", model: "m", status: "success", session_id: "s", user_id: "u" },
    });
    await expect(sendChatMessage({ message: "Hello" }, "csrf-token")).rejects.toBeInstanceOf(ApiError);
  });
});

describe("workflow services", () => {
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
