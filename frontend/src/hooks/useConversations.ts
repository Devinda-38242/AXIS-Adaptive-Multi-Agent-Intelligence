import { useMutation, useQueryClient } from "@tanstack/react-query";
import { deleteConversation } from "../api/conversations";
import type { ConversationSummary } from "../types/auth";

export function removeConversationFromCache(
  current: ConversationSummary[] | undefined,
  conversationId: string,
): ConversationSummary[] | undefined {
  return current?.filter((conversation) => conversation.id !== conversationId);
}

export function shouldResetActiveConversation(
  activeSessionId: string | undefined,
  deletedSessionId: string,
): boolean {
  return activeSessionId === deletedSessionId;
}

export function useDeleteConversation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ conversationId, csrfToken }: { conversationId: string; sessionId: string; csrfToken: string }) =>
      deleteConversation(conversationId, csrfToken),
    onSuccess: (_result, variables) => {
      queryClient.setQueryData<ConversationSummary[]>(["conversations"], (current) =>
        removeConversationFromCache(current, variables.conversationId),
      );
      void queryClient.removeQueries({
        queryKey: ["conversation", variables.sessionId, "messages"],
      });
      void queryClient.invalidateQueries({ queryKey: ["conversations"] });
    },
  });
}
