import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
} from "@xyflow/react";
import type { Edge, Node, NodeProps } from "@xyflow/react";
import { useMemo } from "react";

import { agentDefinitions } from "./agentCatalog";
import type { AgentDefinition } from "./agentCatalog";

import "@xyflow/react/dist/style.css";

interface AgentNodeData extends Record<string, unknown> {
  agent: AgentDefinition;
}

function AgentNode({ data, selected }: NodeProps<Node<AgentNodeData>>) {
  const { agent } = data;
  const Icon = agent.icon;
  const isCore = agent.id === "orchestrator";

  if (isCore) {
    return (
      <div
        className={`axis-agent-node axis-agent-node--core ${
          selected ? "is-selected" : ""
        }`}
      >
        <Handle type="target" position={Position.Left} />
        <Handle type="source" position={Position.Right} />
        <Handle type="source" position={Position.Top} />
        <div className="axis-agent-node__core-rings">
          <div className="axis-agent-node__core-emblem">
            <Icon size={28} strokeWidth={1.45} />
          </div>
        </div>
        <div className="axis-agent-node__core-copy">
          <span>{agent.role}</span>
          <strong>{agent.name}</strong>
          <small>Conditional execution planner</small>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`axis-agent-node ${
        selected ? "is-selected" : ""
      }`}
    >
      <Handle type="target" position={Position.Left} />
      <Handle type="target" position={Position.Top} />
      <Handle type="source" position={Position.Right} />
      <Handle type="source" position={Position.Bottom} />
      <span className="axis-agent-node__icon">
        <Icon size={16} strokeWidth={1.7} />
      </span>
      <span className="axis-agent-node__copy">
        <small>{agent.role}</small>
        <strong>{agent.name}</strong>
      </span>
      <span className="axis-agent-node__registration" title={agent.registeredAs}>
        <span aria-hidden="true" />
      </span>
    </div>
  );
}

const nodeTypes = { agent: AgentNode };

const nodePositions: Record<string, { x: number; y: number }> = {
  dataset_ingestion: { x: 22, y: 272 },
  orchestrator: { x: 315, y: 246 },
  rag_retrieval: { x: 322, y: 62 },
  data_understanding: { x: 568, y: 38 },
  data_processing: { x: 746, y: 154 },
  analytics: { x: 746, y: 294 },
  prediction: { x: 586, y: 454 },
  visualization: { x: 352, y: 486 },
  research: { x: 120, y: 454 },
  reporting: { x: 32, y: 52 },
  response: { x: 32, y: 156 },
};

function createArchitectureEdges(): Edge[] {
  const edgeStyle = {
    stroke: "var(--axis-copper)",
    strokeOpacity: 0.54,
    strokeWidth: 1.15,
  };
  const routeEdge = (source: string, target: string): Edge => ({
    id: `${source}-${target}`,
    source,
    target,
    type: "smoothstep",
    markerEnd: { type: MarkerType.ArrowClosed, color: "var(--axis-copper)" },
    style: edgeStyle,
  });

  return [
    routeEdge("dataset_ingestion", "orchestrator"),
    routeEdge("orchestrator", "rag_retrieval"),
    ...[
      "data_understanding",
      "data_processing",
      "analytics",
      "prediction",
      "visualization",
      "research",
    ].map((agentId) => routeEdge("rag_retrieval", agentId)),
    ...[
      "data_understanding",
      "data_processing",
      "analytics",
      "prediction",
      "visualization",
      "research",
    ].map((agentId) => routeEdge(agentId, "reporting")),
    routeEdge("rag_retrieval", "response"),
    routeEdge("reporting", "response"),
  ];
}

interface AgentEcosystemProps {
  selectedAgentId: string;
  onSelectAgent: (agent: AgentDefinition) => void;
}

export default function AgentEcosystem({
  selectedAgentId,
  onSelectAgent,
}: AgentEcosystemProps) {
  const nodes = useMemo(
    () =>
      agentDefinitions.map((agent) => ({
        id: agent.id,
        type: "agent",
        position: nodePositions[agent.id],
        data: { agent },
        selected: agent.id === selectedAgentId,
        draggable: false,
        selectable: true,
      })),
    [selectedAgentId],
  );
  const edges = useMemo(() => createArchitectureEdges(), []);

  return (
    <div className="axis-ecosystem">
      <div className="axis-ecosystem__legend">
        <span>
          <i className="axis-ecosystem__legend-line" />
          Conditional route
        </span>
        <span>
          <i className="axis-ecosystem__legend-node" />
          Registered workflow node
        </span>
      </div>
      <div className="axis-ecosystem__viewport">
        <div className="axis-ecosystem__canvas">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodeClick={(_event, node) => onSelectAgent(node.data.agent)}
            fitView
            fitViewOptions={{ padding: 0.04, maxZoom: 0.95, minZoom: 0.64 }}
            minZoom={0.55}
            maxZoom={1}
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable
            zoomOnDoubleClick={false}
            zoomOnScroll={false}
            panOnDrag
          >
            <Background
              variant={BackgroundVariant.Dots}
              gap={24}
              size={1}
              color="rgba(228, 185, 141, 0.13)"
            />
            <Controls
              showInteractive={false}
              position="bottom-right"
              aria-label="Agent ecosystem canvas controls"
            />
          </ReactFlow>
        </div>
      </div>
      <p className="axis-ecosystem__note">
        Plan-routed architecture · live node execution is not exposed
      </p>
    </div>
  );
}
