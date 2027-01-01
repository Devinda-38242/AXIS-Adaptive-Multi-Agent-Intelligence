import { useState } from "react";
import type { FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, Bot, MessageSquare, Plus, Trash2, UserRound } from "lucide-react";
import { ApiError } from "../../api/client";
import { getConversationHistory, listConversations } from "../../api/conversations";
import { useAuth } from "../../auth/authContext";
import { useChat } from "../../hooks/useChat";
import { useDatasets } from "../../hooks/useDatasets";
import { shouldResetActiveConversation, useDeleteConversation } from "../../hooks/useConversations";
import type { ConversationSummary } from "../../types/auth";
import type { DatasetSummary } from "../../types/dataset";
import ConversationDeleteDialog from "./ConversationDeleteDialog";
import DatasetRequestSelector from "./DatasetRequestSelector";
import MarkdownMessage from "./MarkdownMessage";
import "./chat.css";

interface Message { role: "user" | "assistant"; text: string }

export default function ChatWorkspace() {
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState<string>();
  const [messages, setMessages] = useState<Message[]>([]);
  const [latest, setLatest] = useState<{ workflowId: string | null; threadId: string | null; status: string | null }>();
  const [conversationToDelete, setConversationToDelete] = useState<ConversationSummary | null>(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState("");
  const [selectedDataset, setSelectedDataset] = useState<DatasetSummary>();
  const [datasetSearch, setDatasetSearch] = useState("");
  const { csrfToken } = useAuth();
  const queryClient = useQueryClient();
  const conversations = useQuery({
    queryKey: ["conversations"],
    queryFn: ({ signal }) => listConversations(signal),
    staleTime: 15_000,
  });
  const chat = useChat();
  const deletion = useDeleteConversation();
  const datasets = useDatasets({ offset: 0, limit: 100, search: datasetSearch, fileFormat: "" });

  function selectDataset(datasetId: string) {
    setSelectedDatasetId(datasetId);
    setSelectedDataset(datasets.data?.items.find((dataset) => dataset.id === datasetId));
  }

  function removeSelectedDataset() {
    setSelectedDatasetId("");
    setSelectedDataset(undefined);
  }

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

  async function confirmDeleteConversation() {
    if (!conversationToDelete || !csrfToken || deletion.isPending) return;
    const deleted = conversationToDelete;
    try {
      await deletion.mutateAsync({
        conversationId: deleted.id,
        sessionId: deleted.session_id,
        csrfToken,
      });
      if (shouldResetActiveConversation(sessionId, deleted.session_id)) newConversation();
      setConversationToDelete(null);
    } catch {
      // Keep the confirmation open and show the normalized API error there.
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || chat.isPending || !csrfToken) return;
    setInput("");
    setMessages((current) => [...current, { role: "user", text: message }]);
    try {
      const result = await chat.mutateAsync({
        request: {
          message,
          session_id: sessionId,
          ...(selectedDatasetId ? { dataset_id: selectedDatasetId } : {}),
        },
        csrfToken,
      });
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
        {conversations.data?.map((item) => <div className={`axis-chat-history__row ${sessionId === item.session_id ? "is-active" : ""}`} key={item.id}>
          <button type="button" className="axis-chat-history__item" onClick={() => void selectConversation(item)}>
            <MessageSquare size={14}/><span>{item.title || "AXIS conversation"}</span>
          </button>
          <button
            type="button"
            className="axis-chat-history__delete"
            aria-label={`Delete conversation ${item.title || "AXIS conversation"}`}
            title="Delete conversation"
            onClick={() => { deletion.reset(); setConversationToDelete(item); }}
          ><Trash2 size={15}/></button>
        </div>)}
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
        <form className="axis-chat__composer" onSubmit={submit}>
          <DatasetRequestSelector
            items={datasets.data?.items ?? []}
            total={datasets.data?.total ?? 0}
            isPending={datasets.isPending}
            isError={datasets.isError}
            search={datasetSearch}
            errorMessage={datasets.isError
              ? datasets.error instanceof ApiError && datasets.error.status === 401
                ? "Your session expired. Sign in again to load datasets."
                : datasets.error instanceof ApiError
                  ? datasets.error.message
                  : "Your datasets could not be loaded."
              : null}
            selectedDatasetId={selectedDatasetId}
            selectedDataset={selectedDataset}
            disabled={datasets.isPending || datasets.isError || chat.isPending}
            onSearch={setDatasetSearch}
            onSelect={(datasetId) => {
              if (!datasetId) removeSelectedDataset();
              else selectDataset(datasetId);
            }}
          />
          <label className="axis-chat__sr-only" htmlFor="axis-chat-input">Message AXIS</label>
          <textarea id="axis-chat-input" rows={2} maxLength={10000} placeholder="Ask AXIS to analyze, explain, or research…" value={input} onChange={(event) => setInput(event.target.value)} disabled={chat.isPending}/>
          <button type="submit" disabled={chat.isPending || !input.trim() || !csrfToken} aria-label="Send message"><ArrowUp size={18}/></button>
          <small>Messages are scoped to your authenticated account.</small>
        </form>
      </section>
      {conversationToDelete && <ConversationDeleteDialog
        title={conversationToDelete.title || "AXIS conversation"}
        isPending={deletion.isPending}
        error={deletion.isError
          ? deletion.error instanceof Error
            ? deletion.error.message
            : "The conversation could not be deleted. Try again."
          : null}
        canSubmit={Boolean(csrfToken)}
        onCancel={() => setConversationToDelete(null)}
        onConfirm={() => void confirmDeleteConversation()}
      />}
    </section>
  );
}
