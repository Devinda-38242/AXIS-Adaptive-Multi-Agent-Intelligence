import { lazy, Suspense } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";

import type { BackendHealth } from "../api/health";
import { useAuth } from "../auth/authContext";
import ChatWorkspace from "../components/chat/ChatWorkspace";
import AppShell from "../components/layout/AppShell";
import AgentCentrePage from "../pages/AgentCentrePage";
import AuthPage from "../pages/AuthPage";
import DashboardPage from "../pages/DashboardPage";
import DatasetCentrePage from "../pages/DatasetCentrePage";
import { EntryPage } from "../pages/EntryPage";
import ModulePlaceholder from "../pages/ModulePlaceholder";
import WorkflowStudioPage from "../pages/WorkflowStudioPage";

const DatasetAnalysisPage = lazy(() => import("../pages/DatasetAnalysisPage"));

function EntryRoute({ health }: { health: BackendHealth }) {
  const auth = useAuth();
  return auth.status === "authenticated"
    ? <Navigate to="/dashboard" replace/>
    : <EntryPage health={health}/>;
}

function ProtectedLayout({ health }: { health: BackendHealth }) {
  const auth = useAuth();
  const location = useLocation();
  if (auth.status === "loading") {
    return <main className="axis-auth-loading"><span/><p>Restoring your secure AXIS session…</p></main>;
  }
  if (auth.status !== "authenticated" || !auth.user) {
    return <Navigate to="/login" replace state={{ from: location }}/>;
  }
  return <AppShell health={health} user={auth.user} onLogout={auth.signOut}/>;
}

const modules = [
  ["knowledge", "Knowledge Centre", "Explore the document knowledge base and retrieval capabilities.", "06"],
  ["visual-intelligence", "Visual Intelligence", "Explore analytical visualisations and insights generated through AXIS.", "07"],
  ["memory", "Memory Centre", "Explore persistent context and memory capabilities.", "08"],
  ["approvals", "Approval Centre", "Reserved space for future human approval and governance capabilities.", "09"],
  ["evaluation", "Evaluation Centre", "Explore agent evaluation, retrieval quality and workflow reliability metrics.", "10"],
  ["reports", "Reports", "Access analytical findings, summaries and generated reports.", "11"],
  ["settings", "Settings", "Review workspace preferences and platform configuration.", "12"],
  ["help", "Help", "Find guidance for the AXIS platform and its available capabilities.", "13"],
];

export default function AppRoutes({ health }: { health: BackendHealth }) {
  return <Routes>
    <Route path="/" element={<EntryRoute health={health}/>}/>
    <Route path="/login" element={<AuthPage mode="login"/>}/>
    <Route path="/register" element={<AuthPage mode="register"/>}/>
    <Route element={<ProtectedLayout health={health}/> }>
      <Route path="/dashboard" element={<DashboardPage health={health}/>}/>
      <Route path="/workspace" element={<ChatWorkspace/>}/>
      <Route path="/workflows" element={<WorkflowStudioPage/>}/>
      <Route path="/agents" element={<AgentCentrePage/>}/>
      <Route path="/data" element={<DatasetCentrePage/>}/>
      <Route path="/data/analyses/:analysisId" element={
        <Suspense fallback={<main className="axis-auth-loading"><span/><p>Loading analysis workspace…</p></main>}>
          <DatasetAnalysisPage/>
        </Suspense>
      }/>
      {modules.map(([path, title, description, number]) => (
        <Route key={path} path={`/${path}`} element={<ModulePlaceholder title={title} description={description} moduleNumber={number}/>}/>
      ))}
      <Route path="*" element={<ModulePlaceholder title="Page not found" description="This route is not part of the AXIS command centre." moduleNumber="—"/>}/>
    </Route>
  </Routes>;
}
