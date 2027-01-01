import { useState } from "react";
import type { FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, Bot, MessageSquare, Plus, UserRound } from "lucide-react";
import { ApiError } from "../../api/client";
import { getConversationHistory, listConversations } from "../../api/conversations";
import { useAuth } from "../../auth/authContext";
import { useChat } from "../../hooks/useChat";
import type { ConversationSummary } from "../../types/auth";
import MarkdownMessage from "./MarkdownMessage";
import "./chat.css";

interface Message { role: "user" | "assistant"; text: string }

export default function ChatWorkspace() {
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState<string>();
  const [messages, setMessages] = useState<Message[]>([]);
  const [latest, setLatest] = useState<{ workflowId: string | null; threadId: string | null; status: string | null }>();
  const { csrfToken } = useAuth();
  const queryClient = useQueryClient();
  const conversations = useQuery({
    queryKey: ["conversations"],
    queryFn: ({ signal }) => listConversations(signal),
    staleTime: 15_000,
  });
  const chat = useChat();

  async function selectConversation(conversation: ConversationSummary) {
    setSessionId(conversation.session_id);
    setLatest(undefined);
    try {
      const result = await queryClient.fetchQuery({
        queryKey: ["conversation", conversation.session_id, "messages"],
        queryFn: ({ signal }) => getConversationHistory(conversation.session_id, signal),
      });
      setMessages(result.messages.flatMap((item): Message[] => item.role === "system" ? [] : [{ role: item.role, text: item.content }]));
    } catch {
      setMessages([]);
    }
  }

  function newConversation() {
    setSessionId(undefined);
    setMessages([]);
    setLatest(undefined);
    chat.reset();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || chat.isPending || !csrfToken) return;
    setInput("");
    setMessages((current) => [...current, { role: "user", text: message }]);
    try {
      const result = await chat.mutateAsync({ request: { message, session_id: sessionId }, csrfToken });
      setSessionId(result.session_id);
      setLatest({ workflowId: result.workflow_id, threadId: result.thread_id, status: result.workflow_status });
      setMessages((current) => [...current, { role: "assistant", text: result.response }]);
      await queryClient.invalidateQueries({ queryKey: ["conversations"] });
    } catch {
      // Keep the submitted message visible; the sanitized mutation error is shown below.
    }
  }

  const errorMessage = chat.error instanceof ApiError ? chat.error.message : chat.error?.message;
  return (
    <section className="axis-chat-layout" aria-label="Chat with AXIS">
      <aside className="axis-chat-history">
        <div className="axis-chat-history__heading"><strong>Conversations</strong><button type="button" onClick={newConversation} aria-label="New conversation"><Plus size={16}/></button></div>
        {conversations.isPending && <p>Loading history…</p>}
        {conversations.isError && <p role="status">Conversation history is unavailable.</p>}
        {conversations.data?.length === 0 && <p>Your conversations will appear here.</p>}
        {conversations.data?.map((item) => <button type="button" key={item.id} className={`axis-chat-history__item ${sessionId === item.session_id ? "is-active" : ""}`} onClick={() => void selectConversation(item)}><MessageSquare size={14}/><span>{item.title || "AXIS conversation"}</span></button>)}
        {conversations.data?.length === 100 && <small>Showing the latest 100 conversations.</small>}
      </aside>
      <section className="axis-chat" aria-label="Current conversation">
        <header className="axis-chat__header"><div><span className="axis-chat__eyebrow">LANGGRAPH WORKFLOW</span><h2>AI Workspace</h2><p>Send a request to the AXIS agent workflow.</p></div><span className="axis-chat__session">{sessionId ? `Session ${sessionId.slice(0, 8)}` : "New session"}</span></header>
        <div className="axis-chat__messages" aria-live="polite">
          {messages.length === 0 && <div className="axis-chat__empty"><Bot size={23}/><strong>Start a conversation with AXIS</strong><p>Responses and workflow metadata come directly from the backend.</p></div>}
          {messages.map((message, index) => <article className={`axis-chat__message axis-chat__message--${message.role}`} key={`${index}-${message.role}`}><span className="axis-chat__avatar">{message.role === "user" ? <UserRound size={16}/> : <Bot size={16}/>}</span><div><small>{message.role === "user" ? "YOU" : "AXIS"}</small>{message.role === "assistant" ? <MarkdownMessage content={message.text}/> : <p>{message.text}</p>}</div></article>)}
          {chat.isPending && <div className="axis-chat__pending" role="status"><span/> AXIS is processing your request…</div>}
          {chat.isError && <p className="axis-chat__error" role="alert">{errorMessage || "The request failed. Please try again."}</p>}
        </div>
        {latest && <footer className="axis-chat__workflow" aria-label="Latest execution metadata"><strong>Latest workflow</strong><span>Status: {latest.status ?? "Not provided"}</span><span>Workflow: <code>{latest.workflowId ?? "Not provided"}</code></span><span>Thread: <code>{latest.threadId ?? "Not provided"}</code></span></footer>}
        <form className="axis-chat__composer" onSubmit={submit}><label className="axis-chat__sr-only" htmlFor="axis-chat-input">Message AXIS</label><textarea id="axis-chat-input" rows={2} maxLength={10000} placeholder="Ask AXIS to analyze, explain, or research…" value={input} onChange={(event) => setInput(event.target.value)} disabled={chat.isPending}/><button type="submit" disabled={chat.isPending || !input.trim() || !csrfToken} aria-label="Send message"><ArrowUp size={18}/></button><small>Messages are scoped to your authenticated account.</small></form>
      </section>
    </section>
  );
}
