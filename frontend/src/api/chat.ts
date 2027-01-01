import { ApiError, apiClient, requireObject } from "./client";
import type { ChatRequest, ChatResponse } from "../types/chat";

export async function sendChatMessage(request: ChatRequest, csrfToken: string, signal?: AbortSignal): Promise<ChatResponse> {
  const { data } = await apiClient.post<unknown>("/api/v1/chat", request, {
    signal,
    timeout: 120_000,
    headers: { "X-CSRF-Token": csrfToken },
  });
  const value = requireObject(data, "chat");
  if (typeof value.response !== "string" || !value.response.trim() || typeof value.session_id !== "string" || typeof value.user_id !== "string" || typeof value.status !== "string" || typeof value.model !== "string") {
    throw new ApiError("The AXIS API returned an incomplete chat response.");
  }
  return value as unknown as ChatResponse;
}
