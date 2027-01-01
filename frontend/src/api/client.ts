import axios, { AxiosError } from "axios";
import { API_BASE_URL, API_TIMEOUT_MS } from "../config/api";

export class ApiError extends Error {
  readonly status?: number;
  readonly code?: string;

  constructor(message: string, status?: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: API_TIMEOUT_MS,
  withCredentials: true,
  headers: { Accept: "application/json", "Content-Type": "application/json" },
});

apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => {
    if (axios.isCancel(error)) return Promise.reject(error);
    if (axios.isAxiosError(error)) {
      const axiosError = error as AxiosError<unknown>;
      const status = axiosError.response?.status;
      if (status === 401 && !axiosError.config?.url?.includes("/auth/login")) {
        window.dispatchEvent(new Event("axis-session-expired"));
      }
      const messageByStatus: Record<number, string> = {
        401: axiosError.config?.url?.includes("/auth/login")
          ? "Email or password is incorrect."
          : "Your AXIS session has expired. Sign in again.",
        400: "The request was not accepted. Check the submitted information.",
        403: "The request could not be verified or access was denied.",
        404: "The requested AXIS resource was not found.",
        409: axiosError.config?.url?.includes("/auth/register")
          ? "Unable to create an account with these details."
          : "This workflow cannot be resumed in its current state.",
        422: "Some request information is invalid.",
        413: "The upload exceeds the configured file size limit.",
        415: "This file type is not supported. Choose a CSV or XLSX file.",
        503: "The AXIS service is temporarily unavailable. Try again later.",
      };
      const message = axiosError.code === "ECONNABORTED"
          ? "The AXIS API took too long to respond. Try again."
          : status
            ? messageByStatus[status] ?? `The AXIS API request failed (HTTP ${status}).`
            : "Cannot reach the AXIS API. Check that the backend is running.";
      return Promise.reject(new ApiError(message, status, axiosError.code));
    }
    return Promise.reject(new ApiError("The AXIS API returned an unexpected error."));
  },
);

export function requireObject(value: unknown, context: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new ApiError(`The AXIS API returned an invalid ${context} response.`);
  }
  return value as Record<string, unknown>;
}
