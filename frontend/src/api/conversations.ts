import { ApiError, apiClient, requireObject } from "./client";
import type { ConversationHistory, ConversationSummary } from "../types/auth";

export async function listConversations(signal?: AbortSignal): Promise<ConversationSummary[]> {
  const { data } = await apiClient.get<unknown>("/api/v1/conversations", { signal });
  if (!Array.isArray(data)) throw new ApiError("The AXIS API returned an invalid conversation list.");
  return data.map((item) => {
    const value = requireObject(item, "conversation");
    if (typeof value.id !== "string" || typeof value.session_id !== "string" || typeof value.created_at !== "string" || typeof value.updated_at !== "string") {
      throw new ApiError("The AXIS API returned an incomplete conversation summary.");
    }
    return value as unknown as ConversationSummary;
  });
}

export async function getConversationHistory(sessionId: string, signal?: AbortSignal): Promise<ConversationHistory> {
  const { data } = await apiClient.get<unknown>(`/api/v1/conversations/${encodeURIComponent(sessionId)}/messages`, { signal });
  const value = requireObject(data, "conversation history");
  if (typeof value.session_id !== "string" || !Array.isArray(value.messages)) {
    throw new ApiError("The AXIS API returned an incomplete conversation history.");
  }
  return value as unknown as ConversationHistory;
}

export async function deleteConversation(conversationId: string, csrfToken: string): Promise<void> {
  await apiClient.delete(`/api/v1/conversations/${encodeURIComponent(conversationId)}`, {
    headers: { "X-CSRF-Token": csrfToken },
  });
}
