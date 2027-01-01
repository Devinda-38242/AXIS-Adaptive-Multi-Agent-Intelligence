import { describe, expect, it } from "vitest";
import type { ConversationSummary } from "../types/auth";
import { removeConversationFromCache, shouldResetActiveConversation } from "./useConversations";

const conversations: ConversationSummary[] = [
  { id: "conversation-1", session_id: "session-1", title: "First", created_at: "2026-01-01", updated_at: "2026-01-01" },
  { id: "conversation-2", session_id: "session-2", title: "Second", created_at: "2026-01-02", updated_at: "2026-01-02" },
];

describe("conversation deletion cache behavior", () => {
  it("removes only the deleted conversation from the sidebar cache", () => {
    expect(removeConversationFromCache(conversations, "conversation-1")).toEqual([conversations[1]]);
    expect(removeConversationFromCache(undefined, "conversation-1")).toBeUndefined();
  });

  it("resets the workspace only when its active session was deleted", () => {
    expect(shouldResetActiveConversation("session-1", "session-1")).toBe(true);
    expect(shouldResetActiveConversation("session-1", "session-2")).toBe(false);
    expect(shouldResetActiveConversation(undefined, "session-1")).toBe(false);
  });
});
