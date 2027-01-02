import {
  Activity,
  ArrowUpRight,
  BarChart3,
  CalendarDays,
  Clock3,
  Database,
  FileText,
  RefreshCw,
  RotateCcw,
  UploadCloud,
  Workflow,
} from "lucide-react";
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";

import { ApiError } from "../api/client";
import type { BackendHealth } from "../api/health";
import AgentEcosystem from "../components/dashboard/AgentEcosystem";
import { agentDefinitions } from "../components/dashboard/agentCatalog";
import type { AgentDefinition } from "../components/dashboard/agentCatalog";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";
import StatusIndicator from "../components/ui/StatusIndicator";
import { useAuth } from "../auth/authContext";
import { backendHealthKey } from "../hooks/useBackendHealth";
import { useDatasetAnalysisSummary, useDatasets } from "../hooks/useDatasets";
import { useResumeWorkflow, useWorkflows } from "../hooks/useWorkflow";
import type { DatasetSummary } from "../types/dataset";
import type { WorkflowStatus } from "../types/workflow";

import "./dashboard.css";

interface DashboardPageProps {
  health: BackendHealth;
}

const specialistAgentIds = new Set([
  "data_understanding",
  "data_processing",
  "analytics",
  "prediction",
  "visualization",
  "research",
  "reporting",
]);
const specialists = agentDefinitions.filter((agent) => specialistAgentIds.has(agent.id));

function formatLocalDate(value: Date) {
  return new Intl.DateTimeFormat(undefined, {
    weekday: "long",
    month: "long",
    day: "numeric",
    year: "numeric",
  }).format(value);
}

function formatDateTime(value: string | null | undefined) {
  if (!value) return "Not recorded";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not recorded";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function errorText(error: Error | null) {
  return error instanceof ApiError
    ? error.message
    : error?.message ?? "The request could not be completed.";
}

function workflowStatusKind(status: WorkflowStatus) {
  if (status === "COMPLETED") return "success" as const;
  if (status === "FAILED") return "error" as const;
  if (status === "INTERRUPTED") return "warning" as const;
  if (status === "RUNNING") return "active" as const;
  if (status === "RETRYING") return "pending" as const;
  return "idle" as const;
}

function analysisStatus(status: DatasetSummary["latest_analysis_status"]) {
  if (status === "COMPLETED") return { status: "success" as const, label: "Analysis complete" };
  if (status === "FAILED") return { status: "error" as const, label: "Analysis failed" };
  if (status === "INTERRUPTED") return { status: "warning" as const, label: "Analysis interrupted" };
  if (status === "RUNNING") return { status: "active" as const, label: "Analysis running" };
  if (status === "PENDING") return { status: "pending" as const, label: "Analysis queued" };
  return { status: "idle" as const, label: "Not analysed" };
}

export default function DashboardPage({ health }: DashboardPageProps) {
  const [selectedAgent, setSelectedAgent] = useState<AgentDefinition>(agentDefinitions[0]);
  const { csrfToken } = useAuth();
  const queryClient = useQueryClient();
  const datasets = useDatasets({
    offset: 0,
    search: "",
    fileFormat: "",
    limit: 5,
    refetchIntervalMs: 60_000,
  });
  const analyses = useDatasetAnalysisSummary();
  const workflows = useWorkflows({
    offset: 0,
    limit: 5,
    status: "",
    search: "",
    activeRefreshIntervalMs: 30_000,
  });
  const resume = useResumeWorkflow();
  const backendHealthy = health.state === "connected";
  const statusCounts = Object.fromEntries(
    (workflows.data?.status_counts ?? []).map((item) => [item.status, item.count]),
  ) as Partial<Record<WorkflowStatus, number>>;
  const activeWorkflowCount = (statusCounts.RUNNING ?? 0) + (statusCounts.RETRYING ?? 0);
  const failedWorkflowCount = (statusCounts.FAILED ?? 0) + (statusCounts.INTERRUPTED ?? 0);
  const recentActivities = useMemo(() => {
    const datasetItems = (datasets.data?.items ?? []).map((dataset) => ({
      id: `dataset-${dataset.id}`,
      kind: "Dataset upload",
      title: dataset.name,
      detail: `${dataset.file_format.toUpperCase()} · ${dataset.row_count.toLocaleString()} rows`,
      timestamp: dataset.created_at,
      href: dataset.latest_analysis_id
        ? `/data/analyses/${encodeURIComponent(dataset.latest_analysis_id)}`
        : "/data#catalogue",
    }));
    const workflowItems = (workflows.data?.items ?? []).map((workflow) => ({
      id: `workflow-${workflow.workflow_id}`,
      kind: workflow.execution_type ?? "AXIS Workflow",
      title: workflow.status,
      detail: `Workflow · ${workflow.current_stage ?? "Stage not reported"}`,
      timestamp: workflow.updated_at,
      href: `/workflows?workflow_id=${encodeURIComponent(workflow.workflow_id)}`,
    }));
    return [...datasetItems, ...workflowItems]
      .sort((left, right) => (Date.parse(right.timestamp) || 0) - (Date.parse(left.timestamp) || 0))
      .slice(0, 5);
  }, [datasets.data, workflows.data]);
  const metrics = [
    {
      label: "Uploaded datasets",
      value: datasets.data?.total,
      detail: datasets.isError ? "Dataset catalogue unavailable" : "Owned by your account",
      icon: Database,
    },
    {
      label: "Completed analyses",
      value: analyses.data?.completed_total,
      detail: analyses.isError ? "Analysis summary unavailable" : "Persisted completed runs",
      icon: BarChart3,
    },
    {
      label: "Active workflows",
      value: workflows.data ? activeWorkflowCount : undefined,
      detail: "Running or retrying",
      icon: Workflow,
    },
    {
      label: "Completed workflows",
      value: statusCounts.COMPLETED,
      detail: "Backend-recorded total",
      icon: ArrowUpRight,
    },
    {
      label: "Failed or interrupted",
      value: workflows.data ? failedWorkflowCount : undefined,
      detail: "Backend-recorded total",
      icon: Activity,
    },
    {
      label: "Specialist agents",
      value: specialists.length,
      detail: "Implemented nodes · live activity not exposed",
      icon: FileText,
    },
  ];

  return (
    <motion.div
      className="axis-dashboard"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.32, ease: "easeOut" }}
    >
      <header className="axis-dashboard__heading">
        <div className="axis-dashboard__identity">
          <img
            src="/branding/axis-icon.png"
            alt=""
            className="axis-dashboard__brand-icon"
          />
          <div>
            <span className="axis-dashboard__eyebrow">INTELLIGENCE COMMAND CENTRE</span>
            <h1>AXIS Dashboard</h1>
            <p>Your multi-agent intelligence platform at a glance</p>
          </div>
        </div>
        <div className="axis-dashboard__meta">
          <StatusIndicator
            status={backendHealthy ? "online" : health.state === "checking" ? "idle" : "offline"}
            label={backendHealthy ? "API responding" : health.state === "checking" ? "Checking API" : health.state === "error" ? "API check error" : "API unavailable"}
          />
          <span>
            <CalendarDays size={14} aria-hidden="true" />
            {formatLocalDate(new Date())}
          </span>
          <span>
            <Clock3 size={14} aria-hidden="true" />
            Last checked {health.state === "connected" ? formatDateTime(health.checkedAt) : "Not recorded"}
          </span>
        </div>
      </header>

      <section className="axis-dashboard__metrics" aria-label="Platform metrics">
        {metrics.map((metric, index) => {
          const Icon = metric.icon;
          return (
            <motion.article
              className="axis-metric-card"
              key={metric.label}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: index * 0.045, duration: 0.25 }}
            >
              <span className="axis-metric-card__icon">
                <Icon size={17} strokeWidth={1.7} aria-hidden="true" />
              </span>
              <span className="axis-metric-card__label">{metric.label}</span>
              <strong className="axis-metric-card__value">
                {metric.value == null ? "—" : metric.value.toLocaleString()}
              </strong>
              <span className="axis-metric-card__detail">{metric.detail}</span>
            </motion.article>
          );
        })}
      </section>

      <div className="axis-dashboard__primary-grid">
        <Panel
          title="Agent ecosystem"
          description="Registered AXIS workflow architecture"
          className="axis-dashboard__ecosystem-panel"
          action={
            <span className="axis-dashboard__architecture-tag">
              {specialists.length} SPECIALISTS + ORCHESTRATOR
            </span>
          }
        >
          <AgentEcosystem
            selectedAgentId={selectedAgent.id}
            onSelectAgent={setSelectedAgent}
          />
        </Panel>

        <div className="axis-dashboard__side-stack">
          <Panel
            title="Workflow activity"
            description="Recent persisted executions"
            className="axis-dashboard__workflow-panel"
            action={
              <StatusIndicator
                status={activeWorkflowCount > 0 ? "active" : "idle"}
                label={`${activeWorkflowCount} active`}
              />
            }
          >
            {workflows.isPending ? (
              <div className="axis-dashboard__list-state" role="status">Loading workflow activity…</div>
            ) : workflows.isError ? (
              <div className="axis-dashboard__list-state is-error" role="alert">{errorText(workflows.error)}</div>
            ) : workflows.data.items.length === 0 ? (
              <div className="axis-dashboard__list-state">No workflow executions recorded yet.</div>
            ) : (
              <div className="axis-dashboard__item-list">
                {workflows.data.items.map((workflow) => (
                  <article className="axis-dashboard__workflow-item" key={workflow.workflow_id}>
                    <Link
                      className="axis-dashboard__item-main"
                      to={`/workflows?workflow_id=${encodeURIComponent(workflow.workflow_id)}`}
                    >
                      <span className="axis-dashboard__item-title">
                        {workflow.execution_type ?? "AXIS Workflow"}
                      </span>
                      <span className="axis-dashboard__item-detail">
                        {workflow.current_stage ?? "Stage not reported"} · {formatDateTime(workflow.started_at ?? workflow.created_at)}
                      </span>
                    </Link>
                    <div className="axis-dashboard__item-status">
                      <StatusIndicator status={workflowStatusKind(workflow.status)} label={workflow.status} />
                      {workflow.resumable && csrfToken && (
                        <Button
                          variant="ghost"
                          className="axis-dashboard__resume-button"
                          icon={<RotateCcw size={12} />}
                          disabled={resume.isPending}
                          onClick={() => resume.mutate({ workflowId: workflow.workflow_id, csrfToken })}
                          aria-label={`Resume workflow ${workflow.workflow_id}`}
                        >
                          Resume
                        </Button>
                      )}
                    </div>
                    <span className="axis-dashboard__item-time">
                      {workflow.completed_at
                        ? `Completed ${formatDateTime(workflow.completed_at)}`
                        : workflow.resumable
                          ? "Recovery available"
                          : `Updated ${formatDateTime(workflow.updated_at)}`}
                    </span>
                  </article>
                ))}
              </div>
            )}
            {resume.isError && <p className="axis-dashboard__notice is-error" role="alert">{errorText(resume.error)}</p>}
            {resume.isSuccess && <p className="axis-dashboard__notice" role="status">{resume.data.message}</p>}
            <Link className="axis-dashboard__panel-link" to="/workflows">Open Workflow Studio</Link>
          </Panel>

          <Panel
            title="Agent details"
            description="Selected registered workflow node"
            className="axis-dashboard__agent-panel"
          >
            <div className="axis-dashboard__agent-summary">
              <span className="axis-dashboard__agent-avatar">
                {(() => {
                  const Icon = selectedAgent.icon;
                  return <Icon size={19} strokeWidth={1.6} aria-hidden="true" />;
                })()}
              </span>
              <div>
                <span className="axis-dashboard__agent-role">{selectedAgent.role}</span>
                <h3>{selectedAgent.name}</h3>
              </div>
              <StatusIndicator status="idle" label="Implemented" />
            </div>
            <p className="axis-dashboard__agent-description">{selectedAgent.description}</p>
            <div className="axis-dashboard__agent-facts">
              <div>
                <span>Graph node</span>
                <code>{selectedAgent.registeredAs}</code>
              </div>
              <div>
                <span>Runtime activity</span>
                <small>Not exposed by the API</small>
              </div>
            </div>
          </Panel>

          <Panel title="Quick actions" description="Continue to an existing AXIS workspace">
            <nav className="axis-dashboard__quick-actions" aria-label="Dashboard quick actions">
              <Link to="/data#upload"><UploadCloud size={15} />Upload dataset</Link>
              <Link to="/data#catalogue"><Database size={15} />Dataset Centre</Link>
              <Link to="/data#catalogue"><BarChart3 size={15} />Analyse dataset</Link>
              <Link to="/workspace"><Activity size={15} />AI Workspace</Link>
              <Link to="/workflows"><Workflow size={15} />Workflow Studio</Link>
            </nav>
          </Panel>
        </div>
      </div>

      <div className="axis-dashboard__bottom-grid">
        <Panel
          title="Dataset activity"
          description="Recently uploaded files from your catalogue"
          className="axis-dashboard__dataset-panel"
        >
          {datasets.isPending ? (
            <div className="axis-dashboard__list-state" role="status">Loading datasets…</div>
          ) : datasets.isError ? (
            <div className="axis-dashboard__list-state is-error" role="alert">{errorText(datasets.error)}</div>
          ) : datasets.data.items.length === 0 ? (
            <div className="axis-dashboard__list-state">
              No datasets uploaded yet. <Link to="/data#upload">Upload a dataset</Link> to get started.
            </div>
          ) : (
            <div className="axis-dashboard__item-list">
              {datasets.data.items.map((dataset) => {
                const analysis = analysisStatus(dataset.latest_analysis_status);
                return (
                  <article className="axis-dashboard__dataset-item" key={dataset.id}>
                    <Link
                      className="axis-dashboard__item-main"
                      to={dataset.latest_analysis_id
                        ? `/data/analyses/${encodeURIComponent(dataset.latest_analysis_id)}`
                        : "/data#catalogue"}
                    >
                      <span className="axis-dashboard__item-title">{dataset.name}</span>
                      <span className="axis-dashboard__item-detail">
                        {dataset.file_format.toUpperCase()} · {dataset.row_count.toLocaleString()} rows · {dataset.column_count} columns
                      </span>
                    </Link>
                    <StatusIndicator status={analysis.status} label={analysis.label} />
                    <time className="axis-dashboard__item-time" dateTime={dataset.created_at}>
                      Uploaded {formatDateTime(dataset.created_at)}
                    </time>
                    {dataset.latest_analysis_id && (
                      <Link
                        className="axis-dashboard__text-link"
                        to={`/data/analyses/${encodeURIComponent(dataset.latest_analysis_id)}`}
                      >
                        Open latest analysis
                      </Link>
                    )}
                  </article>
                );
              })}
            </div>
          )}
          <Link className="axis-dashboard__panel-link" to="/data">Open Dataset Centre</Link>
        </Panel>

        <Panel
          title="Recent activity summary"
          description={`${recentActivities.length} recent dataset and workflow events`}
          className="axis-dashboard__activity-panel"
        >
          {datasets.isError && workflows.isError ? (
            <div className="axis-dashboard__list-state is-error" role="alert">
              Dataset and workflow activity could not be loaded.
            </div>
          ) : (datasets.isPending || workflows.isPending) && recentActivities.length === 0 ? (
            <div className="axis-dashboard__list-state" role="status">Loading recent activity…</div>
          ) : recentActivities.length === 0 ? (
            <div className="axis-dashboard__list-state">No recent dataset or workflow activity is available.</div>
          ) : (
            <ol className="axis-dashboard__activity-list">
              {recentActivities.map((item) => (
                <li key={item.id}>
                  <span className="axis-dashboard__activity-dot" aria-hidden="true" />
                  <Link to={item.href}>
                    <span>{item.kind} · {item.title}</span>
                    <small>{item.detail} · {formatDateTime(item.timestamp)}</small>
                  </Link>
                </li>
              ))}
            </ol>
          )}
        </Panel>

        <Panel
          title="System health"
          description="Backend connectivity"
          className="axis-dashboard__health-panel"
          action={
            <Button
              variant="ghost"
              className="axis-dashboard__refresh-button"
              icon={<RefreshCw size={13} />}
              onClick={() => void queryClient.invalidateQueries({ queryKey: backendHealthKey })}
              aria-label="Refresh backend health"
            >
              Refresh
            </Button>
          }
        >
          <div className="axis-dashboard__health-summary">
            <span className={`axis-dashboard__health-emblem ${backendHealthy ? "is-healthy" : ""}`}>
              <Activity size={18} aria-hidden="true" />
            </span>
            <div>
              <strong>{backendHealthy ? "Backend responding" : "Backend not verified"}</strong>
              <span>
                {backendHealthy
                  ? `Health endpoint · ${health.state === "connected" ? health.application : ""}`
                  : "Health endpoint could not confirm availability"}
              </span>
            </div>
          </div>
          <div className="axis-dashboard__health-rows">
            <div>
              <span>Operational status</span>
              <strong>{backendHealthy ? "Connected" : health.state === "checking" ? "Checking" : "Unavailable"}</strong>
            </div>
            <div>
              <span>Environment</span>
              <strong>{health.state === "connected" ? health.environment : "Not reported"}</strong>
            </div>
            <div>
              <span>Agent activity telemetry</span>
              <strong>Not exposed</strong>
            </div>
          </div>
        </Panel>
      </div>
    </motion.div>
  );
}
