import { useState } from "react";
import type { FormEvent } from "react";
import { RefreshCw, RotateCcw, Workflow } from "lucide-react";
import { ApiError } from "../api/client";
import { useAuth } from "../auth/authContext";
import { useResumeWorkflow, useWorkflowDetails, useWorkflowStatus } from "../hooks/useWorkflow";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";

export default function WorkflowStudioPage() {
  const { csrfToken } = useAuth();
  const [input, setInput] = useState("");
  const [workflowId, setWorkflowId] = useState<string>();
  const status = useWorkflowStatus(workflowId);
  const details = useWorkflowDetails(workflowId);
  const resume = useResumeWorkflow();

  function lookup(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (input.trim()) setWorkflowId(input.trim());
  }
  const error = status.error ?? details.error ?? resume.error;
  const errorMessage = error instanceof ApiError ? error.message : error?.message;

  return <div className="axis-dashboard">
    <header className="axis-dashboard__heading"><div className="axis-dashboard__identity"><div><span className="axis-dashboard__eyebrow">EXECUTION INSPECTION</span><h1>Workflow Studio</h1><p>Inspect a workflow returned by AXIS chat or recover it when the backend allows.</p></div></div></header>
    <Panel title="Find workflow" description="Workflow IDs are returned by successful chat requests.">
      <form onSubmit={lookup} style={{ display: "flex", gap: 10, flexWrap: "wrap" }}><input aria-label="Workflow ID" placeholder="Paste workflow ID" value={input} onChange={(event) => setInput(event.target.value)} style={{ flex: "1 1 280px", minHeight: 40, padding: "0 12px", color: "var(--text-primary)", background: "var(--bg-primary)", border: "1px solid var(--border-default)", borderRadius: 8 }}/><Button type="submit" variant="secondary" disabled={!input.trim()}>Inspect</Button></form>
    </Panel>
    {!workflowId ? <Panel title="No workflow selected" description="Enter an ID from an AXIS chat response to retrieve live backend metadata."><div style={{ display: "flex", alignItems: "center", gap: 12, color: "var(--text-muted)" }}><Workflow size={20}/><span>The API does not expose a workflow list or history endpoint.</span></div></Panel> : <>
      <Panel title="Workflow status" description="Live status is refreshed while the backend reports an active execution." action={<Button variant="ghost" icon={<RefreshCw size={14}/>} onClick={() => { void status.refetch(); void details.refetch(); }}>Refresh</Button>}>
        {status.isPending ? <p>Loading workflow status…</p> : status.data ? <div className="axis-dashboard__health-rows"><div><span>Workflow ID</span><strong style={{ overflowWrap: "anywhere" }}>{status.data.workflow_id}</strong></div><div><span>Status</span><strong>{status.data.status}</strong></div><div><span>Current stage</span><strong>{status.data.current_stage ?? "Not reported"}</strong></div><div><span>Failed node</span><strong>{status.data.failed_node ?? "None reported"}</strong></div><div><span>Retries</span><strong>{status.data.retry_count} / {status.data.max_retries}</strong></div><div><span>Recovery attempts</span><strong>{status.data.recovery_attempts}</strong></div><div><span>Recovery availability</span><strong>{status.data.resumable ? "Available" : "Unavailable"}</strong></div><div><span>Thread ID</span><strong style={{ overflowWrap: "anywhere" }}>{status.data.thread_id}</strong></div></div> : <p>Workflow status is not available.</p>}
      </Panel>
      {details.data && <Panel title="Execution details" description="Persisted workflow history reported by the backend."><div style={{ display: "grid", gap: 9, color: "var(--text-secondary)", fontSize: 13 }}><span>Created: {details.data.created_at}</span><span>Updated: {details.data.updated_at}</span><span>Started: {details.data.started_at ?? "Not reported"}</span><span>User message persisted: {String(details.data.user_message_persisted)}</span><span>Assistant message persisted: {String(details.data.assistant_message_persisted)}</span><span>Memory extraction completed: {String(details.data.memory_extracted)}</span>{details.data.last_error_type && <span>Last error type: {details.data.last_error_type}</span>}<strong style={{ marginTop: 8 }}>Execution history</strong>{details.data.execution_history.length ? details.data.execution_history.map((entry, index) => <pre key={index} style={{ margin: 0, whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{JSON.stringify(entry, null, 2)}</pre>) : <span>No history entries returned.</span>}</div></Panel>}
      {status.data?.resumable && csrfToken && <Panel title="Recover workflow" description="Recovery is available because the backend reports this workflow as resumable."><Button variant="secondary" icon={<RotateCcw size={15}/>} disabled={resume.isPending} onClick={() => resume.mutate({ workflowId, csrfToken })}>{resume.isPending ? "Resuming…" : "Resume workflow"}</Button></Panel>}
      {resume.data?.response && <Panel title="Recovered AXIS response"><p style={{ whiteSpace: "pre-wrap", lineHeight: 1.6 }}>{resume.data.response}</p></Panel>}
      {errorMessage && <p role="alert" style={{ color: "#f1b0a4" }}>{errorMessage}</p>}
    </>}
  </div>;
}
