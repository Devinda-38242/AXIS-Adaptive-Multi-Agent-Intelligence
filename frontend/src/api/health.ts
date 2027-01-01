import { apiClient, requireObject } from "./client";
import { ApiError } from "./client";

export interface HealthPayload {
  status: "healthy";
  application: string;
  environment: string;
}

export type BackendHealth =
  | { state: "checking" }
  | (HealthPayload & { state: "connected"; checkedAt: string })
  | { state: "unavailable" | "error"; checkedAt?: string };

export async function fetchBackendHealth(signal?: AbortSignal): Promise<HealthPayload> {
  const response = await apiClient.get<unknown>("/health", { signal });
  const payload = requireObject(response.data, "health");
  if (payload.status !== "healthy" || typeof payload.application !== "string" || typeof payload.environment !== "string") {
    throw new ApiError("The AXIS API returned an invalid health response.");
  }
  return { status: "healthy", application: payload.application, environment: payload.environment };
}
