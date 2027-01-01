import {
  Activity,
  BarChart3,
  Bot,
  BrainCircuit,
  CircleHelp,
  Database,
  FileText,
  GitBranch,
  LayoutDashboard,
  Network,
  Settings,
  ShieldCheck,
  Workflow,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";

export interface NavigationItem {
  label: string;
  path: string;
  icon: LucideIcon;
}

export interface NavigationGroup {
  label: string;
  items: NavigationItem[];
}

export const navigationGroups: NavigationGroup[] = [
  {
    label: "COMMAND",
    items: [
      { label: "Dashboard", path: "/dashboard", icon: LayoutDashboard },
      { label: "AI Workspace", path: "/workspace", icon: Bot },
      { label: "Workflow Studio", path: "/workflows", icon: Workflow },
    ],
  },
  {
    label: "INTELLIGENCE",
    items: [
      { label: "Agent Centre", path: "/agents", icon: Network },
      { label: "Data Centre", path: "/data", icon: Database },
      { label: "Knowledge Centre", path: "/knowledge", icon: BrainCircuit },
      { label: "Memory Centre", path: "/memory", icon: GitBranch },
      {
        label: "Visual Intelligence",
        path: "/visual-intelligence",
        icon: BarChart3,
      },
      { label: "Reports", path: "/reports", icon: FileText },
    ],
  },
  {
    label: "GOVERNANCE",
    items: [
      { label: "Approval Centre", path: "/approvals", icon: ShieldCheck },
      { label: "Evaluation Centre", path: "/evaluation", icon: Activity },
    ],
  },
  {
    label: "SYSTEM",
    items: [
      { label: "Settings", path: "/settings", icon: Settings },
      { label: "Help", path: "/help", icon: CircleHelp },
    ],
  },
];
