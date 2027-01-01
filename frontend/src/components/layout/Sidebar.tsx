
import { ChevronLeft } from "lucide-react";
import { NavLink } from "react-router-dom";

import type { BackendHealth } from "../../api/health";
import { navigationGroups } from "./navigation";

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
  onNavigate?: () => void;
  health: BackendHealth;
}

export default function Sidebar({
  collapsed,
  onToggle,
  onNavigate,
  health,
}: SidebarProps) {
  return (
    <aside
      className={`axis-sidebar ${collapsed ? "axis-sidebar--collapsed" : ""}`}
    >
      <div className="axis-sidebar__brand">
        <NavLink
          to="/"
          className="axis-sidebar__brand-link"
          aria-label="AXIS Dashboard"
          onClick={onNavigate}
        >
          <img
            src="/branding/axis-icon.png"
            alt=""
            className="axis-sidebar__logo"
          />
          <span className="axis-sidebar__brand-name">AXIS</span>
        </NavLink>

        <button
          type="button"
          className="axis-sidebar__toggle"
          onClick={onToggle}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          <ChevronLeft size={17} />
        </button>
      </div>

      <nav className="axis-sidebar__navigation" aria-label="Main navigation">
        {navigationGroups.map((group) => (
          <div className="axis-sidebar__group" key={group.label}>
            <div className="axis-sidebar__section-label">{group.label}</div>
            {group.items.map((item) => {
              const Icon = item.icon;

              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === "/"}
                  aria-label={item.label}
                  onClick={onNavigate}
                  title={collapsed ? item.label : undefined}
                  className={({ isActive }) =>
                    `axis-sidebar__link ${
                      isActive ? "axis-sidebar__link--active" : ""
                    }`
                  }
                >
                  <Icon size={19} strokeWidth={1.8} />
                  <span className="axis-sidebar__link-label">
                    {item.label}
                  </span>
                </NavLink>
              );
            })}
          </div>
        ))}
      </nav>

      <div
        className="axis-sidebar__footer"
        title={
          health.state === "connected"
            ? "Backend health verified"
            : "Backend health unavailable"
        }
      >
        <span
          className={`axis-sidebar__health-dot ${
            health.state === "connected" ? "is-healthy" : "is-unavailable"
          }`}
          aria-hidden="true"
        />
        <div className="axis-sidebar__system-info">
          <span>
            {health.state === "connected"
              ? "Backend connected"
              : "Backend unavailable"}
          </span>
          <small>
            {health.state === "connected"
              ? health.application
              : "Health check not verified"}
          </small>
        </div>
      </div>
    </aside>
  );
}
