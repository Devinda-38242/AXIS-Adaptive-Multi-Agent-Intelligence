import Plot from "react-plotly.js";
import {
  Activity,
  ArrowUpRight,
  CalendarDays,
  Clock3,
  Database,
  RefreshCw,
  Workflow,
} from "lucide-react";
import { motion } from "framer-motion";
import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import type { BackendHealth } from "../api/health";
import AgentEcosystem from "../components/dashboard/AgentEcosystem";
import { agentDefinitions } from "../components/dashboard/agentCatalog";
import type { AgentDefinition } from "../components/dashboard/agentCatalog";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";
import StatusIndicator from "../components/ui/StatusIndicator";
import { backendHealthKey } from "../hooks/useBackendHealth";

import "./dashboard.css";

interface DashboardPageProps {
  health: BackendHealth;
}

const metrics = [
  {
    label: "Active Agents",
    detail: "Runtime agent activity is not exposed",
    icon: Activity,
  },
  {
    label: "Workflows Today",
    detail: "Workflow listing is not exposed",
    icon: Workflow,
  },
  {
    label: "Datasets",
    detail: "Dataset inventory is not exposed",
    icon: Database,
  },
  {
    label: "Success Rate",
    detail: "Historical success data is not exposed",
    icon: ArrowUpRight,
  },
];

const workflowStages = [
  "Dataset intake",
  "Orchestrator",
  "RAG / retrieval",
  "Plan-selected specialists",
  "Reporting when required",
  "Final response",
];

function formatLocalDate(value: Date) {
  return new Intl.DateTimeFormat(undefined, {
    weekday: "long",
    month: "long",
    day: "numeric",
    year: "numeric",
  }).format(value);
}

function formatLocalTime(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(value));
}

export default function DashboardPage({ health }: DashboardPageProps) {
  const [selectedAgent, setSelectedAgent] = useState<AgentDefinition>(
    agentDefinitions[0],
  );
  const queryClient = useQueryClient();
  const backendHealthy = health.state === "connected";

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
            <span className="axis-dashboard__eyebrow">
              INTELLIGENCE COMMAND CENTRE
            </span>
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
            Last checked{" "}
            {health.state === "connected" ? formatLocalTime(health.checkedAt) : "—"}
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
              <strong className="axis-metric-card__value">—</strong>
              <span className="axis-metric-card__detail">{metric.detail}</span>
            </motion.article>
          );
        })}
      </section>

      <div className="axis-dashboard__primary-grid">
        <Panel
          title="Agent ecosystem"
          description="Plan-routed workflow architecture"
          className="axis-dashboard__ecosystem-panel"
          action={
            <span className="axis-dashboard__architecture-tag">
              {agentDefinitions.length} REGISTERED NODES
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
            title="Active workflow"
            description="Live execution telemetry"
            className="axis-dashboard__workflow-panel"
            action={
              <StatusIndicator status="idle" label="Not available" />
            }
          >
            <div className="axis-dashboard__workflow-empty">
              <span className="axis-dashboard__empty-icon">
                <Workflow size={19} aria-hidden="true" />
              </span>
              <div>
                <strong>Workflow state unavailable</strong>
                <p>
                  The current API does not expose a workflow list or live
                  execution feed.
                </p>
              </div>
            </div>
            <div className="axis-dashboard__stage-map">
              <div className="axis-dashboard__stage-map-heading">
                <span>WORKFLOW STAGE MAP</span>
                <span>ARCHITECTURE ONLY</span>
              </div>
              <ol>
                {workflowStages.map((stage, index) => (
                  <li key={stage}>
                    <span className="axis-dashboard__stage-index">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span>{stage}</span>
                  </li>
                ))}
              </ol>
            </div>
          </Panel>

          <Panel
            title="Agent details"
            description="Selected workflow node"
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
                <span className="axis-dashboard__agent-role">
                  {selectedAgent.role}
                </span>
                <h3>{selectedAgent.name}</h3>
              </div>
              <StatusIndicator status="idle" label="Registered" />
            </div>
            <p className="axis-dashboard__agent-description">
              {selectedAgent.description}
            </p>
            <div className="axis-dashboard__agent-facts">
              <div>
                <span>Graph node</span>
                <code>{selectedAgent.registeredAs}</code>
              </div>
              <div>
                <span>Tool inventory</span>
                <small>Not exposed by the current API</small>
              </div>
            </div>
          </Panel>
        </div>
      </div>

      <div className="axis-dashboard__bottom-grid">
        <Panel
          title="System health"
          description="Backend reachability"
          className="axis-dashboard__health-panel"
          action={
            <Button
              variant="ghost"
              className="axis-dashboard__refresh-button"
              icon={<RefreshCw size={13} />}
              onClick={() =>
                void queryClient.invalidateQueries({
                  queryKey: backendHealthKey,
                })
              }
              aria-label="Refresh backend health"
            >
              Refresh
            </Button>
          }
        >
          <div className="axis-dashboard__health-summary">
            <span
              className={`axis-dashboard__health-emblem ${
                backendHealthy ? "is-healthy" : ""
              }`}
            >
              <Activity size={18} aria-hidden="true" />
            </span>
            <div>
              <strong>
                {backendHealthy ? "Backend responding" : "Backend not verified"}
              </strong>
              <span>
                {backendHealthy
                  ? `Health endpoint · ${health.state === "connected" ? health.application : ""}`
                  : "Health endpoint could not confirm availability"}
              </span>
            </div>
          </div>
          <div className="axis-dashboard__health-rows">
            <div>
              <span>Environment</span>
              <strong>{health.state === "connected" ? health.environment : health.state === "checking" ? "Checking" : "Unavailable"}</strong>
            </div>
            <div>
              <span>Resource telemetry</span>
              <strong>Not exposed</strong>
            </div>
          </div>
        </Panel>

        <Panel
          title="Performance overview"
          description="Monitoring history"
          className="axis-dashboard__performance-panel"
          action={
            <span className="axis-dashboard__architecture-tag">NO SERIES</span>
          }
        >
          <div
            className="axis-dashboard__plot"
            role="img"
            aria-label="Performance chart is unavailable because the backend does not expose monitoring history."
          >
            <Plot
              data={[]}
              layout={{
                autosize: true,
                height: 190,
                margin: { l: 38, r: 12, t: 8, b: 30 },
                paper_bgcolor: "rgba(0,0,0,0)",
                plot_bgcolor: "rgba(0,0,0,0)",
                font: { family: "Inter, Segoe UI, sans-serif", color: "#a9a097", size: 11 },
                showlegend: false,
                xaxis: {
                  showgrid: false,
                  zeroline: false,
                  showline: true,
                  linecolor: "rgba(228,185,141,0.12)",
                  tickfont: { color: "#80776e", size: 10 },
                  title: { text: "Time", font: { size: 11, color: "#a9a097" } },
                },
                yaxis: {
                  showgrid: true,
                  gridcolor: "rgba(228,185,141,0.07)",
                  zeroline: false,
                  showline: false,
                  tickfont: { color: "#80776e", size: 10 },
                  title: {
                    text: "Performance",
                    font: { size: 11, color: "#a9a097" },
                  },
                },
                annotations: [
                  {
                    text: "Monitoring history is not exposed by the current API",
                    xref: "paper",
                    yref: "paper",
                    x: 0.5,
                    y: 0.5,
                    showarrow: false,
                    font: { size: 12, color: "#898077" },
                  },
                ],
              }}
              config={{ displayModeBar: false, responsive: true, staticPlot: true }}
              useResizeHandler
              style={{ width: "100%", height: "190px" }}
            />
          </div>
        </Panel>

        <Panel
          title="Recent activity"
          description="Workflow and report events"
          className="axis-dashboard__activity-panel"
        >
          <div className="axis-dashboard__activity-empty">
            <span className="axis-dashboard__activity-mark" aria-hidden="true" />
            <strong>Activity feed unavailable</strong>
            <p>
              Workflow and report history endpoints are not currently exposed.
            </p>
          </div>
        </Panel>
      </div>
    </motion.div>
  );
}
