import { ApiError, apiClient, requireObject } from "./client";
import type { WorkflowDetailResponse, WorkflowResumeResponse, WorkflowStatus, WorkflowStatusResponse } from "../types/workflow";

const statuses: WorkflowStatus[] = ["PENDING", "RUNNING", "RETRYING", "INTERRUPTED", "COMPLETED", "FAILED"];

function parseStatus(data: unknown): WorkflowStatusResponse {
  const value = requireObject(data, "workflow status");
  if (typeof value.workflow_id !== "string" || typeof value.thread_id !== "string" || typeof value.user_id !== "string" || !statuses.includes(value.status as WorkflowStatus) || typeof value.resumable !== "boolean" || typeof value.retry_count !== "number" || typeof value.max_retries !== "number" || typeof value.recovery_attempts !== "number") {
    throw new ApiError("The AXIS API returned an incomplete workflow status response.");
  }
  return value as unknown as WorkflowStatusResponse;
}

function parseDetails(data: unknown): WorkflowDetailResponse {
  const value = requireObject(data, "workflow details");
  if (typeof value.workflow_id !== "string" || typeof value.thread_id !== "string" || typeof value.user_id !== "string" || !statuses.includes(value.status as WorkflowStatus) || typeof value.resumable !== "boolean" || !Array.isArray(value.execution_history)) {
    throw new ApiError("The AXIS API returned an incomplete workflow details response.");
  }
  return value as unknown as WorkflowDetailResponse;
}

function parseResume(data: unknown): WorkflowResumeResponse {
  const value = requireObject(data, "workflow recovery");
  if (typeof value.workflow_id !== "string" || typeof value.thread_id !== "string" || typeof value.user_id !== "string" || !statuses.includes(value.status as WorkflowStatus) || typeof value.message !== "string") {
    throw new ApiError("The AXIS API returned an incomplete workflow recovery response.");
  }
  return value as unknown as WorkflowResumeResponse;
}

export async function getWorkflowStatus(workflowId: string, signal?: AbortSignal): Promise<WorkflowStatusResponse> {
  const { data } = await apiClient.get<unknown>(`/api/v1/workflows/${encodeURIComponent(workflowId)}/status`, { signal });
  return parseStatus(data);
}

export async function getWorkflowDetails(workflowId: string, signal?: AbortSignal): Promise<WorkflowDetailResponse> {
  const { data } = await apiClient.get<unknown>(`/api/v1/workflows/${encodeURIComponent(workflowId)}`, { signal });
  return parseDetails(data);
}

export async function resumeWorkflow(workflowId: string, csrfToken: string, signal?: AbortSignal): Promise<WorkflowResumeResponse> {
  const { data } = await apiClient.post<unknown>(`/api/v1/workflows/${encodeURIComponent(workflowId)}/resume`, undefined, {
    signal,
    timeout: 120_000,
    headers: { "X-CSRF-Token": csrfToken },
  });
  return parseResume(data);
}
