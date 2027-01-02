import { useState } from "react";
import { Outlet, useLocation } from "react-router-dom";

import type { BackendHealth } from "../../api/health";
import type { AuthUser } from "../../types/auth";
import Sidebar from "./Sidebar";
import Topbar from "./Topbar";
import MobileDrawer from "./MobileDrawer";

import "./layout.css";

const pageTitles: Record<string, string> = {
  "/dashboard": "Dashboard",
  "/workspace": "AI Workspace",
  "/workflows": "Workflow Studio",
  "/agents": "Agent Centre",
  "/data": "Data Centre",
  "/knowledge": "Knowledge Centre",
  "/visual-intelligence": "Visual Intelligence",
  "/memory": "Memory Centre",
  "/approvals": "Approval Centre",
  "/evaluation": "Evaluation Centre",
  "/reports": "Reports",
  "/settings": "Settings",
  "/help": "Help",
};

interface AppShellProps {
  health: BackendHealth;
  user: AuthUser;
  onLogout: () => Promise<void>;
}

export default function AppShell({ health, user, onLogout }: AppShellProps) {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);

  const location = useLocation();
  const pageTitle = location.pathname.startsWith("/data/analyses/")
    ? "Dataset Analysis"
    : pageTitles[location.pathname] ?? "AXIS Intelligence";

  return (
    <div className="axis-app-shell">
      <div className="axis-atmosphere" aria-hidden="true">
        <svg viewBox="0 0 1600 1000" preserveAspectRatio="none">
          <path d="M-120 840 C250 670 350 1020 770 850 S1260 670 1720 780" />
          <path d="M-100 885 C220 725 420 1040 800 885 S1270 735 1700 820" />
          <path d="M720 -90 C890 80 1140 15 1280 155 S1500 200 1715 90" />
          <path d="M810 -120 C960 35 1165 50 1310 175 S1515 220 1710 130" />
        </svg>
      </div>

      <div className="axis-desktop-sidebar">
        <Sidebar
          collapsed={sidebarCollapsed}
          health={health}
          onToggle={() => setSidebarCollapsed((previous) => !previous)}
        />
      </div>

      <div className="axis-app-main">
        <Topbar
          title={pageTitle}
          health={health}
          user={user}
          onLogout={onLogout}
          onMenuClick={() => setMobileDrawerOpen(true)}
        />

        <main className="axis-page-content">
          <Outlet />
        </main>
      </div>

      <MobileDrawer
        isOpen={mobileDrawerOpen}
        health={health}
        onClose={() => setMobileDrawerOpen(false)}
      />
    </div>
  );
}
