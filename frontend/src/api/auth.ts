import { ApiError, apiClient, requireObject } from "./client";
import type { AuthUser, LoginPayload, RegisterPayload } from "../types/auth";

function parseUser(data: unknown): AuthUser {
  const value = requireObject(data, "account");
  if (typeof value.id !== "string" || typeof value.email !== "string" || typeof value.full_name !== "string" || typeof value.created_at !== "string") {
    throw new ApiError("The AXIS API returned an incomplete account response.");
  }
  return value as unknown as AuthUser;
}

export async function fetchCsrfToken(): Promise<string> {
  const { data } = await apiClient.get<unknown>("/api/v1/auth/csrf");
  const value = requireObject(data, "security token");
  if (typeof value.csrf_token !== "string" || !value.csrf_token) {
    throw new ApiError("The AXIS API could not prepare a secure session.");
  }
  return value.csrf_token;
}

export async function getCurrentUser(): Promise<AuthUser> {
  const { data } = await apiClient.get<unknown>("/api/v1/auth/me");
  return parseUser(data);
}

export async function registerAccount(payload: RegisterPayload, csrfToken: string): Promise<AuthUser> {
  const { data } = await apiClient.post<unknown>("/api/v1/auth/register", payload, {
    headers: { "X-CSRF-Token": csrfToken },
  });
  return parseUser(data);
}

export async function loginAccount(payload: LoginPayload, csrfToken: string): Promise<AuthUser> {
  const { data } = await apiClient.post<unknown>("/api/v1/auth/login", payload, {
    headers: { "X-CSRF-Token": csrfToken },
  });
  return parseUser(data);
}

export async function logoutAccount(csrfToken: string): Promise<void> {
  await apiClient.post("/api/v1/auth/logout", undefined, {
    headers: { "X-CSRF-Token": csrfToken },
  });
}
