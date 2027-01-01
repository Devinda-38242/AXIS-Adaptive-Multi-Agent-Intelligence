import { useMutation } from "@tanstack/react-query";
import { sendChatMessage } from "../api/chat";
import type { ChatRequest } from "../types/chat";

export function useChat() {
  return useMutation({
    mutationFn: ({ request, csrfToken }: { request: ChatRequest; csrfToken: string }) => sendChatMessage(request, csrfToken),
  });
}
