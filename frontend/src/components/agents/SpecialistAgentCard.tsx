import { Bot } from "lucide-react";

import StatusIndicator from "../ui/StatusIndicator";
import { agentDefinitions } from "../dashboard/agentCatalog";
import type { SpecialistAgentInfo } from "../../types/agent";

interface SpecialistAgentCardProps {
  agent: SpecialistAgentInfo;
  selected: boolean;
  onSelect: () => void;
}

function formatTime(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Time not recorded"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

export default function SpecialistAgentCard({
  agent,
  selected,
  onSelect,
}: SpecialistAgentCardProps) {
  const Icon = agentDefinitions.find((definition) => definition.id === agent.id)?.icon ?? Bot;
  const latestExecution = agent.recent_executions[0];

  return (
    <button
      type="button"
      className={`axis-agent-card ${selected ? "is-selected" : ""}`}
      onClick={onSelect}
      aria-pressed={selected}
      aria-label={`Inspect ${agent.name}`}
    >
      <span className="axis-agent-card__heading">
        <span className="axis-agent-card__icon"><Icon size={18} aria-hidden="true" /></span>
        <span className="axis-agent-card__identity">
          <strong>{agent.name}</strong>
          <small>SPECIALIST AGENT</small>
        </span>
        <StatusIndicator
          status={agent.registration_status === "registered" ? "idle" : "offline"}
          label={agent.registration_status === "registered" ? "Registered" : "Not registered"}
        />
      </span>
      <span className="axis-agent-card__responsibility">{agent.responsibility}</span>
      <span className="axis-agent-card__capabilities">
        <strong>Supported operations</strong>
        {agent.capabilities.slice(0, 2).map((capability) => (
          <small key={capability}>{capability}</small>
        ))}
      </span>
      <span className="axis-agent-card__signals">
        <span>Availability <strong>Unknown</strong></span>
        <span>Current execution <strong>Not reported</strong></span>
      </span>
      <span className="axis-agent-card__footer">
        <span>{agent.performance.execution_count.toLocaleString()} invocations · 30 days</span>
        <span>
          {latestExecution
            ? `Latest ${latestExecution.outcome.toLowerCase()} · ${formatTime(latestExecution.completed_at)}`
            : "No recorded invocation"}
        </span>
      </span>
    </button>
  );
}
