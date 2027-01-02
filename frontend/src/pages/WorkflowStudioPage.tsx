import { useState } from "react";
import { Activity, ArrowLeft, ArrowRight, Clock3, RefreshCw, RotateCcw, Search, Workflow } from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";

import { ApiError } from "../api/client";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";
import StatusIndicator from "../components/ui/StatusIndicator";
import { useAuth } from "../auth/authContext";
import { useResumeWorkflow, useWorkflowDetails, useWorkflowStatus, useWorkflows } from "../hooks/useWorkflow";
import type { WorkflowStatus } from "../types/workflow";
import "./workflow-studio.css";

const PAGE_SIZE = 20;
const statuses: Array<WorkflowStatus | ""> = ["", "PENDING", "RUNNING", "RETRYING", "INTERRUPTED", "COMPLETED", "FAILED"];

function statusKind(status: WorkflowStatus) {
  if (status === "COMPLETED") return "success" as const;
  if (status === "FAILED") return "error" as const;
  if (status === "INTERRUPTED") return "warning" as const;
  if (status === "RUNNING") return "active" as const;
  if (status === "RETRYING") return "pending" as const;
  return "idle" as const;
}

function formatDate(value: string | null | undefined) {
  if (!value) return "Not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Not recorded" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function formatDuration(milliseconds: number | null | undefined) {
  if (milliseconds == null) return "Not available";
  if (milliseconds < 1000) return `${milliseconds} ms`;
  const seconds = milliseconds / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)} sec`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes} min ${Math.floor(seconds % 60)} sec`;
}

function safeError(error: Error | null) {
  return error instanceof ApiError ? error.message : error?.message ?? "The workflow request could not be completed.";
}

export default function WorkflowStudioPage() {
  const { csrfToken } = useAuth();
  const queryClient = useQueryClient();
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState("");
  const [filterStatus, setFilterStatus] = useState<WorkflowStatus | "">("");
  const [searchParams, setSearchParams] = useSearchParams();
  const workflowId = searchParams.get("workflow_id") || undefined;
  const workflows = useWorkflows({ offset, limit: PAGE_SIZE, status: filterStatus, search });
  const status = useWorkflowStatus(workflowId);
  const details = useWorkflowDetails(workflowId);
  const resume = useResumeWorkflow();
  const counts = Object.fromEntries((workflows.data?.status_counts ?? []).map((item) => [item.status, item.count])) as Partial<Record<WorkflowStatus, number>>;

  function selectWorkflow(id: string) {
    const nextParams = new URLSearchParams(searchParams);
    nextParams.set("workflow_id", id);
    setSearchParams(nextParams);
  }

  function refreshAll() {
    void queryClient.invalidateQueries({ queryKey: ["workflows"] });
    if (workflowId) {
      void queryClient.invalidateQueries({ queryKey: ["workflow", workflowId] });
    }
  }

  const selected = details.data;
  const detailError = status.error ?? details.error;

  return (
    <div className="axis-workflows">
      <header className="axis-workflows__heading">
        <div className="axis-workflows__heading-main">
          <span className="axis-workflows__icon"><Workflow size={20} /></span>
          <div><span className="axis-workflows__eyebrow">EXECUTION CONTROL / WORKSPACE 03</span><h1>Workflow Studio</h1><p>Inspect persisted AXIS runs and resume workflows the backend reports as eligible.</p></div>
        </div>
        <Button variant="secondary" icon={<RefreshCw size={14} />} onClick={refreshAll} disabled={workflows.isFetching || status.isFetching || details.isFetching}>Refresh</Button>
      </header>

      <section className="axis-workflows__overview" aria-label="Workflow overview">
        <article><span>Owned workflows</span><strong>{workflows.data ? workflows.data.status_counts.reduce((sum, item) => sum + item.count, 0).toLocaleString() : "—"}</strong><small>Persisted for this account</small></article>
        <article><span>Active</span><strong>{workflows.data ? ((counts.RUNNING ?? 0) + (counts.RETRYING ?? 0)).toLocaleString() : "—"}</strong><small>Running or retrying now</small></article>
        <article><span>Completed</span><strong>{workflows.data ? (counts.COMPLETED ?? 0).toLocaleString() : "—"}</strong><small>Backend recorded</small></article>
        <article><span>Pending / interrupted</span><strong>{workflows.data ? ((counts.PENDING ?? 0) + (counts.INTERRUPTED ?? 0)).toLocaleString() : "—"}</strong><small>Backend status counts</small></article>
      </section>

      <div className={`axis-workflows__workspace ${workflowId ? "has-selection" : ""}`}>
        <Panel title="Workflow executions" description="Search by workflow ID, thread ID or current stage." className="axis-workflows__list-panel">
          <div className="axis-workflows__filters">
            <label className="axis-workflows__search"><Search size={15} /><input value={search} onChange={(event) => { setSearch(event.target.value); setOffset(0); }} aria-label="Search workflows" placeholder="Search workflows" /></label>
            <select value={filterStatus} onChange={(event) => { setFilterStatus(event.target.value as WorkflowStatus | ""); setOffset(0); }} aria-label="Filter workflows by status">
              {statuses.map((value) => <option key={value || "all"} value={value}>{value || "All statuses"}</option>)}
            </select>
          </div>
          {workflows.isPending ? <div className="axis-workflows__empty" role="status"><span className="axis-workflows__spinner" />Loading workflow records…</div> : workflows.isError ? <div className="axis-workflows__empty is-error" role="alert">{safeError(workflows.error)}</div> : workflows.data.items.length === 0 ? <div className="axis-workflows__empty"><Activity size={21} /><strong>{search || filterStatus ? "No matching workflows" : "No workflows recorded yet"}</strong><span>Workflow records will appear after AXIS executes a chat request.</span></div> : <div className="axis-workflows__rows">
            {workflows.data.items.map((item) => <button key={item.workflow_id} type="button" className={`axis-workflows__row ${workflowId === item.workflow_id ? "is-selected" : ""}`} onClick={() => selectWorkflow(item.workflow_id)}>
              <span className="axis-workflows__row-icon"><Workflow size={16} /></span>
              <span className="axis-workflows__row-info"><strong>{item.workflow_id}</strong><small>{item.current_stage ? `Stage · ${item.current_stage}` : `Created · ${formatDate(item.created_at)}`}</small></span>
              <span className="axis-workflows__row-meta"><StatusIndicator status={statusKind(item.status)} label={item.status} /><small>{formatDuration(item.duration_ms)}</small></span>
              {item.resumable && <span className="axis-workflows__eligible">RECOVERY AVAILABLE</span>}
            </button>)}
          </div>}
          <footer className="axis-workflows__pagination"><span>{workflows.data?.total ? `${offset + 1}–${Math.min(offset + PAGE_SIZE, workflows.data.total)} of ${workflows.data.total}` : "No records"}</span><div><Button variant="ghost" disabled={offset === 0} aria-label="Previous workflow page" onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}><ArrowLeft size={14} /></Button><Button variant="ghost" disabled={offset + PAGE_SIZE >= (workflows.data?.total ?? 0)} aria-label="Next workflow page" onClick={() => setOffset(offset + PAGE_SIZE)}><ArrowRight size={14} /></Button></div></footer>
        </Panel>

        <div className="axis-workflows__detail">
          {!workflowId ? <Panel title="Execution details" description="Select a workflow to inspect its persisted status and history."><div className="axis-workflows__detail-empty"><Clock3 size={22} /><strong>No workflow selected</strong><span>Details, lifecycle timestamps and recovery actions are shown here.</span></div></Panel> : status.isPending || details.isPending ? <Panel title="Execution details"><div className="axis-workflows__empty" role="status"><span className="axis-workflows__spinner" />Loading workflow details…</div></Panel> : detailError || !selected ? <Panel title="Execution details"><div className="axis-workflows__empty is-error" role="alert">{safeError(detailError)}</div></Panel> : <>
            <Panel title="Workflow detail" description="Persisted execution metadata for the selected run" action={<StatusIndicator status={statusKind(selected.status)} label={selected.status} />}>
              <div className="axis-workflows__id"><span>Workflow ID</span><code>{selected.workflow_id}</code></div>
              <div className="axis-workflows__facts">
                <div><span>Current stage</span><strong>{selected.current_stage ?? "Not reported"}</strong></div>
                <div><span>Failed node</span><strong>{selected.failed_node ?? "None reported"}</strong></div>
                <div><span>Retries</span><strong>{selected.retry_count} / {selected.max_retries}</strong></div>
                <div><span>Recovery attempts</span><strong>{selected.recovery_attempts}</strong></div>
                <div><span>Duration</span><strong>{formatDuration(selected.duration_ms)}</strong></div>
                <div><span>Recovery</span><strong>{selected.resumable ? "Available" : "Unavailable"}</strong></div>
                <div><span>Created</span><strong>{formatDate(selected.created_at)}</strong></div>
                <div><span>Started</span><strong>{formatDate(selected.started_at)}</strong></div>
                <div><span>Completed</span><strong>{formatDate(selected.completed_at)}</strong></div>
              </div>
              {selected.last_error_type && <div className="axis-workflows__error-summary"><span>Failure recorded</span><strong>{selected.last_error_type}</strong><p>{selected.last_error ?? "The backend recorded a workflow failure."}</p></div>}
              {selected.resumable && csrfToken && <div className="axis-workflows__resume"><div><strong>This workflow can be resumed</strong><span>Eligibility is reported by the backend. Recovery uses the durable workflow checkpoint.</span></div><Button variant="secondary" icon={<RotateCcw size={14} />} disabled={resume.isPending} onClick={() => resume.mutate({ workflowId, csrfToken })}>{resume.isPending ? "Resuming…" : "Resume workflow"}</Button></div>}
              {resume.isError && <p className="axis-workflows__error" role="alert">{safeError(resume.error)}</p>}
              {resume.isSuccess && <p className="axis-workflows__success" role="status">{resume.data.message}</p>}
              {resume.data?.response && <div className="axis-workflows__recovered"><span>Recovered response</span><p>{resume.data.response}</p></div>}
            </Panel>

            <Panel title="Execution history" description="Recorded lifecycle events returned by the backend.">
              {selected.execution_history.length === 0 ? <div className="axis-workflows__empty">No execution history was returned.</div> : <ol className="axis-workflows__timeline">{selected.execution_history.map((entry, index) => {
                const timestamp = typeof entry.timestamp === "string" ? entry.timestamp : null;
                const event = typeof entry.event === "string" ? entry.event : "Workflow event";
                const eventStatus = typeof entry.status === "string" ? entry.status : "Recorded";
                const stage = typeof entry.stage === "string" ? entry.stage : null;
                const retry = typeof entry.retry_attempt === "number" ? entry.retry_attempt : null;
                return <li key={`${timestamp ?? "event"}-${index}`}><span className="axis-workflows__timeline-mark" /><div className="axis-workflows__event"><header><strong>{event.replaceAll("_", " ")}</strong><StatusIndicator status={statuses.includes(eventStatus as WorkflowStatus) ? statusKind(eventStatus as WorkflowStatus) : "idle"} label={eventStatus} /></header><time>{formatDate(timestamp)}</time>{stage && <span>Stage · {stage}</span>}{retry != null && <span>Retry attempt · {retry}</span>}</div></li>;
              })}</ol>}
            </Panel>
          </>}
        </div>
      </div>
    </div>
  );
}
