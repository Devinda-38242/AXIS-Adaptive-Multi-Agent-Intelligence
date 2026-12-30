import {
  Activity,
  BarChart3,
  BrainCircuit,
  Database,
  FileText,
  GitBranch,
  Network,
  Orbit,
  Search,
  Workflow,
} from "lucide-react";

import type { LucideIcon } from "lucide-react";

export interface AgentDefinition {
  id: string;
  name: string;
  role: string;
  description: string;
  registeredAs: string;
  icon: LucideIcon;
}

export const agentDefinitions: AgentDefinition[] = [
  {
    id: "orchestrator",
    name: "AXIS Orchestrator",
    role: "COORDINATION CORE",
    description:
      "Analyses a request, validates an execution plan and routes work to the selected nodes.",
    registeredAs: "orchestrator",
    icon: Network,
  },
  {
    id: "dataset_ingestion",
    name: "Dataset Intake",
    role: "INPUT NODE",
    description: "Loads a local CSV or XLSX dataset into the workflow state.",
    registeredAs: "dataset_ingestion",
    icon: Database,
  },
  {
    id: "rag_retrieval",
    name: "RAG / Retrieval",
    role: "CONTEXT NODE",
    description:
      "Retrieves relevant knowledge context before the execution plan proceeds.",
    registeredAs: "rag_retrieval",
    icon: Search,
  },
  {
    id: "data_understanding",
    name: "Data Understanding",
    role: "SPECIALIST",
    description: "Examines dataset structure, quality and useful characteristics.",
    registeredAs: "data_understanding",
    icon: BrainCircuit,
  },
  {
    id: "data_processing",
    name: "Data Processing",
    role: "SPECIALIST",
    description: "Cleans, transforms and prepares data for requested analysis.",
    registeredAs: "data_processing",
    icon: GitBranch,
  },
  {
    id: "analytics",
    name: "Analytics",
    role: "SPECIALIST",
    description: "Performs statistical analysis and derives business insights.",
    registeredAs: "analytics",
    icon: BarChart3,
  },
  {
    id: "prediction",
    name: "Prediction",
    role: "SPECIALIST",
    description: "Runs predictive analysis when the validated plan requires it.",
    registeredAs: "prediction",
    icon: Activity,
  },
  {
    id: "visualization",
    name: "Visualization",
    role: "SPECIALIST",
    description: "Creates analytical visual outputs from workflow results.",
    registeredAs: "visualization",
    icon: Orbit,
  },
  {
    id: "research",
    name: "Research",
    role: "SPECIALIST",
    description: "Adds research context and synthesis to a selected workflow.",
    registeredAs: "research",
    icon: Search,
  },
  {
    id: "reporting",
    name: "Reporting",
    role: "REPORTING NODE",
    description: "Synthesizes specialist work before the final response.",
    registeredAs: "reporting",
    icon: FileText,
  },
  {
    id: "response",
    name: "Response",
    role: "FINAL NODE",
    description: "Formats the final user-facing workflow response.",
    registeredAs: "response",
    icon: Workflow,
  },
];
