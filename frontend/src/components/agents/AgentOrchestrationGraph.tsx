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

import type { AgentCentreResponse, AgentGraphNode } from "../../types/agent";
import "@xyflow/react/dist/style.css";

interface AgentTopologyNodeData extends Record<string, unknown> {
  node: AgentGraphNode;
}

interface AgentTopologyProps {
  graph: AgentCentreResponse["graph"];
  selectedAgentId: string;
  onSelectAgent: (agentId: string) => void;
}

const positions: Record<string, { x: number; y: number }> = {
  __start__: { x: 10, y: 295 },
  dataset_ingestion: { x: 185, y: 295 },
  orchestrator: { x: 390, y: 295 },
  rag_retrieval: { x: 595, y: 295 },
  data_understanding: { x: 825, y: 20 },
  data_processing: { x: 825, y: 105 },
  analytics: { x: 825, y: 190 },
  prediction: { x: 825, y: 275 },
  visualization: { x: 825, y: 360 },
  research: { x: 825, y: 445 },
  reporting: { x: 1080, y: 295 },
  response: { x: 1300, y: 295 },
  __end__: { x: 1510, y: 295 },
};

function TopologyNode({ data }: NodeProps<Node<AgentTopologyNodeData>>) {
  const { node } = data;
  return (
    <div className={`axis-agent-topology__node is-${node.category}`}>
      <Handle type="target" position={Position.Left} />
      <span>{node.category.replaceAll("_", " ")}</span>
      <strong>{node.label}</strong>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}

const nodeTypes = { topology: TopologyNode };

export default function AgentOrchestrationGraph({
  graph,
  selectedAgentId,
  onSelectAgent,
}: AgentTopologyProps) {
  const nodes = useMemo(
    () =>
      graph.nodes.map((node) => ({
        id: node.id,
        type: "topology",
        position: positions[node.id] ?? { x: 825, y: 530 },
        data: { node },
        selected: node.id === selectedAgentId,
        draggable: false,
        selectable: node.category === "specialist",
      })),
    [graph.nodes, selectedAgentId],
  );
  const edges = useMemo<Edge[]>(
    () =>
      graph.edges.map((edge) => ({
        id: `${edge.source}-${edge.target}`,
        source: edge.source,
        target: edge.target,
        type: "smoothstep",
        markerEnd: { type: MarkerType.ArrowClosed, color: "var(--axis-copper)" },
        style: {
          stroke: "var(--axis-copper)",
          strokeOpacity: 0.45,
          strokeWidth: 1.1,
        },
      })),
    [graph.edges],
  );

  return (
    <div className="axis-agent-topology">
      <div className="axis-agent-topology__legend">
        <span><i className="is-specialist" />Specialist agent</span>
        <span><i className="is-orchestration" />Orchestration</span>
        <span><i className="is-infrastructure" />Infrastructure</span>
      </div>
      <div className="axis-agent-topology__viewport" aria-label="Compiled AXIS workflow topology">
        <div className="axis-agent-topology__canvas">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodeClick={(_event, node) => {
              if (node.data.node.category === "specialist") onSelectAgent(node.id);
            }}
            fitView
            fitViewOptions={{ padding: 0.04, minZoom: 0.32, maxZoom: 0.9 }}
            minZoom={0.28}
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
              aria-label="Agent Centre graph controls"
            />
          </ReactFlow>
        </div>
      </div>
      <p className="axis-agent-topology__note">
        Arrows are possible conditional edges from the compiled graph. The orchestrator routes a
        validated plan sequentially; this does not represent independent agent-to-agent messaging.
      </p>
    </div>
  );
}
