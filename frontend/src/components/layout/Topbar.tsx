import { Bell, ChevronRight, CircleUserRound, LogOut, Menu, Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { FormEvent } from "react";
import { useLocation, useNavigate } from "react-router-dom";

import type { BackendHealth } from "../../api/health";
import type { AuthUser } from "../../types/auth";
import { navigationGroups } from "./navigation";

interface TopbarProps {
  onMenuClick: () => void;
  health: BackendHealth;
  title?: string;
  user: AuthUser;
  onLogout: () => Promise<void>;
}

export default function Topbar({
  onMenuClick,
  health,
  title = "Dashboard",
  user,
  onLogout,
}: TopbarProps) {
  const [search, setSearch] = useState("");
  const [searchOpen, setSearchOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const [logoutError, setLogoutError] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();

  const destinations = useMemo(
    () => navigationGroups.flatMap((group) => group.items),
    [],
  );
  const results = destinations
    .filter((item) => item.label.toLowerCase().includes(search.trim().toLowerCase()))
    .slice(0, 5);

  function navigateTo(path: string) {
    navigate(path);
    setSearch("");
    setSearchOpen(false);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (search.trim() && results.length > 0) {
      navigateTo(results[0].path);
    }
  }

  async function handleLogout() {
    setLoggingOut(true);
    setLogoutError(false);
    try {
      await onLogout();
      navigate("/", { replace: true });
    } catch {
      setLogoutError(true);
    } finally {
      setLoggingOut(false);
    }
  }

  return (
    <header className="axis-topbar">
      <div className="axis-topbar__context">
        <button
          type="button"
          className="axis-topbar__menu"
          onClick={onMenuClick}
          aria-label="Open navigation"
        >
          <Menu size={21} />
        </button>

        <div className="axis-topbar__breadcrumb">
          <span>AXIS</span>
          <ChevronRight size={13} aria-hidden="true" />
          <span className="axis-topbar__current-page">{title}</span>
        </div>
      </div>

      <div className="axis-topbar__search-wrap">
        <form className="axis-topbar__search" role="search" onSubmit={handleSubmit}>
          <Search size={17} aria-hidden="true" />
          <input
            aria-label="Search across AXIS"
            placeholder="Search across AXIS..."
            value={search}
            onChange={(event) => {
              setSearch(event.target.value);
              setSearchOpen(true);
            }}
            onFocus={() => setSearchOpen(true)}
            onBlur={() => window.setTimeout(() => setSearchOpen(false), 120)}
          />
          <span className="axis-topbar__search-hint">NAVIGATE</span>
        </form>

        {searchOpen && search.trim() && (
          <div className="axis-topbar__search-results">
            {results.length > 0 ? (
              results.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    type="button"
                    key={item.path}
                    className="axis-topbar__search-result"
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => navigateTo(item.path)}
                  >
                    <Icon size={16} aria-hidden="true" />
                    <span>{item.label}</span>
                    <span className="axis-topbar__result-path">{item.path}</span>
                  </button>
                );
              })
            ) : (
              <p className="axis-topbar__search-empty">No AXIS sections match.</p>
            )}
          </div>
        )}
      </div>

      <div className="axis-topbar__actions">
        <button
          type="button"
          className="axis-topbar__icon-button"
          aria-label="Notifications"
          title="Notifications are not connected"
          disabled
        >
          <Bell size={19} />
        </button>
        <div
          className={`axis-topbar__health ${
          health.state === "connected" ? "is-healthy" : "is-unavailable"
          }`}
          aria-label={
            health.state === "connected"
              ? "Backend health verified"
              : "Backend health unavailable"
          }
          title={
            health.state === "connected"
              ? `Backend API responding · ${health.environment}`
              : health.state === "checking" ? "Checking backend API" : "Backend health has not been verified"
          }
        >
          <span className="axis-topbar__status-dot" aria-hidden="true" />
          <span>{health.state === "connected" ? "Connected" : health.state === "checking" ? "Checking" : health.state === "error" ? "Error" : "Unavailable"}</span>
        </div>
        <div className="axis-topbar__profile" title={user.email}>
          <span className="axis-topbar__profile-icon">
            <CircleUserRound size={18} />
          </span>
          <span className="axis-topbar__profile-label">
            <strong>{user.full_name}</strong>
            <small>{location.pathname === "/dashboard" ? "Command centre" : title}</small>
          </span>
        </div>
        <button type="button" className="axis-topbar__icon-button" onClick={() => void handleLogout()} disabled={loggingOut} aria-label="Sign out" title={logoutError ? "Sign out failed. Try again." : "Sign out"}>
          <LogOut size={18}/>
        </button>
      </div>
    </header>
  );
}
