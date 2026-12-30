import axios from "axios";

export type BackendHealth =
  | {
      status: "healthy";
      application: string;
      environment: string;
      checkedAt: string;
    }
  | {
      status: "unavailable";
      checkedAt: string;
    };

interface HealthPayload {
  status: string;
  application: string;
  environment: string;
}

const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || undefined,
  timeout: 3000,
});

function isHealthPayload(value: unknown): value is HealthPayload {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const payload = value as Record<string, unknown>;
  return (
    typeof payload.status === "string" &&
    typeof payload.application === "string" &&
    typeof payload.environment === "string"
  );
}

export async function fetchBackendHealth(): Promise<BackendHealth> {
  const checkedAt = new Date().toISOString();

  try {
    const response = await apiClient.get<unknown>("/health");
    if (!isHealthPayload(response.data) || response.data.status !== "healthy") {
      return { status: "unavailable", checkedAt };
    }

    return {
      ...response.data,
      status: "healthy",
      checkedAt: new Date().toISOString(),
    };
  } catch {
    return { status: "unavailable", checkedAt };
  }
}
