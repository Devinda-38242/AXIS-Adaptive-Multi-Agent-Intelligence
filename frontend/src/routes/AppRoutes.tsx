import { Route, Routes } from "react-router-dom";

import type { BackendHealth } from "../api/health";
import AppShell from "../components/layout/AppShell";
import DashboardPage from "../pages/DashboardPage";
import ModulePlaceholder from "../pages/ModulePlaceholder";

interface AppRoutesProps {
  health: BackendHealth;
}

const modules = [
  {
    path: "/",
    title: "Dashboard",
    description: "Your central overview of the AXIS intelligence platform, its agents, workflows and system activity.",
    number: "01",
  },
  {
    path: "workspace",
    title: "AI Workspace",
    description: "Interact with AXIS, submit analytical requests and work with your datasets.",
    number: "02",
  },
  {
    path: "workflows",
    title: "Workflow Studio",
    description: "Explore agent orchestration, workflow execution stages and execution history.",
    number: "03",
  },
  {
    path: "agents",
    title: "Agent Centre",
    description: "Explore the specialist agents and their responsibilities within AXIS.",
    number: "04",
  },
  {
    path: "data",
    title: "Data Centre",
    description: "Your workspace for datasets, data previews and data intelligence.",
    number: "05",
  },
  {
    path: "knowledge",
    title: "Knowledge Centre",
    description: "Explore the document knowledge base and retrieval capabilities.",
    number: "06",
  },
  {
    path: "visual-intelligence",
    title: "Visual Intelligence",
    description: "Explore analytical visualisations and insights generated through AXIS.",
    number: "07",
  },
  {
    path: "memory",
    title: "Memory Centre",
    description: "Explore persistent context and memory capabilities.",
    number: "08",
  },
  {
    path: "approvals",
    title: "Approval Centre",
    description: "Reserved space for future human approval and governance capabilities.",
    number: "09",
  },
  {
    path: "evaluation",
    title: "Evaluation Centre",
    description: "Explore agent evaluation, retrieval quality and workflow reliability metrics.",
    number: "10",
  },
  {
    path: "reports",
    title: "Reports",
    description: "Access analytical findings, summaries and generated reports.",
    number: "11",
  },
  {
    path: "settings",
    title: "Settings",
    description: "Review workspace preferences and platform configuration.",
    number: "12",
  },
  {
    path: "help",
    title: "Help",
    description: "Find guidance for the AXIS platform and its available capabilities.",
    number: "13",
  },
];

export default function AppRoutes({ health }: AppRoutesProps) {
  return (
    <Routes>
      <Route element={<AppShell health={health} />}>
        {modules.map((module) => (
          <Route
            key={module.path}
            path={module.path}
            element={
              module.path === "/" ? (
                <DashboardPage health={health} />
              ) : (
                <ModulePlaceholder
                  title={module.title}
                  description={module.description}
                  moduleNumber={module.number}
                />
              )
            }
          />
        ))}
        <Route
          path="*"
          element={
            <ModulePlaceholder
              title="Page not found"
              description="This route is not part of the AXIS command centre."
              moduleNumber="—"
            />
          }
        />
      </Route>
    </Routes>
  );
}