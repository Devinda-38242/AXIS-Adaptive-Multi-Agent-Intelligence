import { Activity, Clock3, Network, RefreshCw, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";

import { ApiError } from "../api/client";
import AgentOrchestrationGraph from "../components/agents/AgentOrchestrationGraph";
import SpecialistAgentCard from "../components/agents/SpecialistAgentCard";
import Button from "../components/ui/Button";
import Panel from "../components/ui/Panel";
import StatusIndicator from "../components/ui/StatusIndicator";
import { useAgentCentre } from "../hooks/useAgents";
import type { AgentExecutionActivity, SpecialistAgentInfo } from "../types/agent";
import "./agent-centre.css";

function errorText(error: Error | null) {
  return error instanceof ApiError
    ? error.message
    : error?.message ?? "The Agent Centre request could not be completed.";
}

function formatDateTime(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Not recorded"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function formatDuration(value: number | null) {
  if (value == null) return "Not measured";
  return value >= 1_000 ? `${(value / 1_000).toFixed(2)} s` : `${value.toFixed(1)} ms`;
}

function activityStatus(outcome: AgentExecutionActivity["outcome"]) {
  return outcome === "COMPLETED"
    ? { status: "success" as const, label: "Completed" }
    : { status: "error" as const, label: "Failed" };
}

function ExecutionHistory({ executions }: { executions: AgentExecutionActivity[] }) {
  if (executions.length === 0) {
    return <p className="axis-agent-centre__empty-inline">No invocations were recorded in the last 30 days.</p>;
  }
  return (
    <ol className="axis-agent-centre__history">
      {executions.map((execution) => {
        const outcome = activityStatus(execution.outcome);
        return (
          <li key={execution.event_id}>
            <StatusIndicator status={outcome.status} label={outcome.label} />
            <div className="axis-agent-centre__history-main">
              <strong>{execution.agent_name} invocation</strong>
              <span>
                Workflow state: {execution.workflow_status} · Duration: {formatDuration(execution.duration_ms)}
              </span>
              <time dateTime={execution.started_at}>
                {formatDateTime(execution.started_at)}
              </time>
            </div>
            <Link
              to={`/workflows?workflow_id=${encodeURIComponent(execution.workflow_id)}`}
              className="axis-agent-centre__workflow-link"
            >
              Open workflow
            </Link>
          </li>
        );
      })}
    </ol>
  );
}

function AgentDetails({ agent }: { agent: SpecialistAgentInfo }) {
  const performance = agent.performance;
  return (
    <Panel
      title={`${agent.name} details`}
      description="Registered implementation, measured invocation outcomes, and recent history"
      className="axis-agent-centre__detail-panel"
    >
      <div className="axis-agent-centre__detail-signals">
        <StatusIndicator
          status={agent.registration_status === "registered" ? "idle" : "offline"}
          label={agent.registration_status === "registered" ? "Registered in graph" : "Not registered"}
        />
        <StatusIndicator status="idle" label="Availability unknown" />
        <StatusIndicator status="idle" label="Current execution unknown" />
      </div>

      <section className="axis-agent-centre__responsibility">
        <h3>Responsibility</h3>
        <p>{agent.responsibility}</p>
      </section>

      <section className="axis-agent-centre__capabilities">
        <h3>Supported tools and operations</h3>
        <ul>{agent.capabilities.map((capability) => <li key={capability}>{capability}</li>)}</ul>
      </section>

      <section className="axis-agent-centre__performance">
        <div className="axis-agent-centre__section-heading">
          <div>
            <h3>Execution performance</h3>
            <p>Persisted node invocations · last 30 days · retries count as separate invocations</p>
          </div>
          <span>{performance.execution_count.toLocaleString()} total</span>
        </div>
        {performance.execution_count === 0 ? (
          <p className="axis-agent-centre__empty-inline">Not yet measured: no invocations were recorded in this window.</p>
        ) : (
          <dl className="axis-agent-centre__metric-list">
            <div><dt>Completed</dt><dd>{performance.successful_executions.toLocaleString()}</dd></div>
            <div><dt>Failed</dt><dd>{performance.failed_executions.toLocaleString()}</dd></div>
            <div><dt>Measured durations</dt><dd>{performance.measured_duration_count.toLocaleString()} / {performance.execution_count.toLocaleString()}</dd></div>
            <div><dt>Average duration</dt><dd>{formatDuration(performance.average_duration_ms)}</dd></div>
            <div><dt>Median duration</dt><dd>{formatDuration(performance.median_duration_ms)}</dd></div>
            <div><dt>Minimum / maximum</dt><dd>{formatDuration(performance.minimum_duration_ms)} / {formatDuration(performance.maximum_duration_ms)}</dd></div>
          </dl>
        )}
      </section>

      <section className="axis-agent-centre__evaluation">
        <h3>Evaluation results</h3>
        <p>Not yet measured — {agent.evaluation_status === "not_measured" ? "evaluation results are not persisted by specialist agent." : "No persisted evaluation record is available."}</p>
      </section>

      <section className="axis-agent-centre__agent-history">
        <h3>Recent execution history</h3>
        <ExecutionHistory executions={agent.recent_executions} />
      </section>
    </Panel>
  );
}

function LoadingState() {
  return <div className="axis-agent-centre__state" role="status">Loading registered agents and execution records…</div>;
}

export default function AgentCentrePage() {
  const [selectedAgentId, setSelectedAgentId] = useState<string>();
  const centre = useAgentCentre();
  const data = centre.data;
  const selectedAgent = data?.agents.find((agent) => agent.id === selectedAgentId)
    ?? data?.agents.find((agent) => agent.performance.execution_count > 0)
    ?? data?.agents[0];

  return (
    <div className="axis-agent-centre">
      <header className="axis-agent-centre__heading">
        <span className="axis-agent-centre__brand-icon"><Network size={23} /></span>
        <div>
          <span className="axis-agent-centre__eyebrow">ORCHESTRATION / MODULE 04</span>
          <h1>Agent Centre</h1>
          <p>Inspect registered specialist nodes, their supported operations, and recorded execution evidence.</p>
        </div>
        <Button
          variant="secondary"
          icon={<RefreshCw size={14} />}
          onClick={() => void centre.refetch()}
          disabled={centre.isFetching}
        >
          {centre.isFetching ? "Refreshing…" : "Refresh"}
        </Button>
      </header>

      {centre.isPending ? (
        <LoadingState />
      ) : centre.isError ? (
        <div className="axis-agent-centre__state is-error" role="alert">
          <strong>Agent information is unavailable.</strong>
          <span>{errorText(centre.error)}</span>
          <Button variant="secondary" onClick={() => void centre.refetch()}>Retry</Button>
        </div>
      ) : !data || data.agents.length === 0 ? (
        <div className="axis-agent-centre__state">No specialist agent registrations were returned by the compiled workflow graph.</div>
      ) : (
        <>
          <section className="axis-agent-centre__overview" aria-label="Agent Centre overview">
            <article>
              <span>Registered specialists</span>
              <strong>{data.overview.registered_specialist_agents.toLocaleString()}</strong>
              <small>Verified against compiled graph nodes</small>
            </article>
            <article>
              <span>Available agents</span>
              <strong>{data.overview.available_agents == null ? "Not measured" : data.overview.available_agents.toLocaleString()}</strong>
              <small>{data.availability_note}</small>
            </article>
            <article>
              <span>Currently executing</span>
              <strong>{data.overview.currently_executing_agents == null ? "Not reported" : data.overview.currently_executing_agents.toLocaleString()}</strong>
              <small>No persisted in-progress node signal</small>
            </article>
            <article>
              <span>Completed invocations</span>
              <strong>{data.overview.completed_agent_executions.toLocaleString()}</strong>
              <small>Last {data.overview.metrics_window_days} days</small>
            </article>
            <article>
              <span>Failed invocations</span>
              <strong>{data.overview.failed_agent_executions.toLocaleString()}</strong>
              <small>{data.overview.total_agent_executions.toLocaleString()} recorded in this window</small>
            </article>
          </section>

          <Panel
            title="Orchestration architecture"
            description="Compiled LangGraph topology and conditional routes"
            className="axis-agent-centre__architecture-panel"
            action={<StatusIndicator status="idle" label="Plan-routed execution" />}
          >
            <div className="axis-agent-centre__architecture-copy">
              <p>
                Each workflow enters through dataset ingestion, then passes to the orchestrator and RAG retrieval. The orchestrator-selected plan routes through specialist nodes sequentially; reporting is inserted after specialist work before the final response.
              </p>
              <p>
                Edges show possible conditional graph routes, not concurrent activity or independent agent messaging.
              </p>
            </div>
            <AgentOrchestrationGraph
              graph={data.graph}
              selectedAgentId={selectedAgent?.id ?? ""}
              onSelectAgent={setSelectedAgentId}
            />
          </Panel>

          <section className="axis-agent-centre__directory" aria-labelledby="axis-agent-directory-title">
            <header>
              <div>
                <span className="axis-agent-centre__eyebrow">REGISTERED SPECIALISTS</span>
                <h2 id="axis-agent-directory-title">Agent directory</h2>
              </div>
              <span>{data.agents.length} graph-listed specialist nodes</span>
            </header>
            <div className="axis-agent-centre__cards">
              {data.agents.map((agent) => (
                <SpecialistAgentCard
                  key={agent.id}
                  agent={agent}
                  selected={agent.id === selectedAgent?.id}
                  onSelect={() => setSelectedAgentId(agent.id)}
                />
              ))}
            </div>
          </section>

          <div className="axis-agent-centre__details-grid">
            {selectedAgent ? <AgentDetails agent={selectedAgent} /> : (
              <Panel title="Agent details"><p>Select a specialist to inspect its implementation and records.</p></Panel>
            )}
            <Panel
              title="Recent specialist executions"
              description={`Latest persisted node invocations · last ${data.overview.metrics_window_days} days`}
              className="axis-agent-centre__activity-panel"
              action={<StatusIndicator status="idle" label="Historical records" />}
            >
              {data.recent_executions.length === 0 ? (
                <div className="axis-agent-centre__activity-empty">
                  <Clock3 size={21} />
                  <strong>No invocation records yet</strong>
                  <span>Performance remains unmeasured until a specialist node has a persisted execution event.</span>
                </div>
              ) : (
                <ExecutionHistory executions={data.recent_executions} />
              )}
              <div className="axis-agent-centre__activity-note">
                <ShieldCheck size={15} />
                <span>Only this account’s workflow-linked events are included. Prompts and raw exception details are excluded.</span>
              </div>
            </Panel>
          </div>
          <div className="axis-agent-centre__telemetry-note">
            <Activity size={15} />
            <span>{data.availability_note} {data.evaluation_note}</span>
          </div>
        </>
      )}
    </div>
  );
}
