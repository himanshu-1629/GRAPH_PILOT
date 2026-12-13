import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Brain,
  ChevronDown,
  ChevronRight,
  ClipboardList,
  Compass,
  Cpu,
  Home,
  Info,
  LayoutDashboard,
  Menu,
  Network,
  RefreshCw,
  Waves,
  X,
} from "lucide-react";
import { useAppState, type PageRoute } from "../../app/providers";

interface NavDef {
  id: PageRoute;
  label: string;
  icon: React.ComponentType<{ size?: number }>;
}

const GUIDED_NAV: NavDef[] = [
  { id: "home", label: "Home", icon: Home },
  { id: "guided-experiment", label: "Guided Experiment", icon: Compass },
  { id: "my-results", label: "My Results", icon: ClipboardList },
  { id: "discover", label: "Discover the Science", icon: BookOpen },
];

const ADVANCED_NAV: NavDef[] = [
  { id: "graph-studio", label: "Graph Studio", icon: Network },
  { id: "quantum-lab", label: "Quantum Lab", icon: Cpu },
  { id: "ml-intelligence", label: "ML Intelligence", icon: Brain },
  { id: "benchmark-lab", label: "Benchmark Lab", icon: BarChart3 },
  { id: "noise-lab", label: "Noise Lab", icon: Waves },
];

const RESEARCH_NAV: NavDef[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  ...ADVANCED_NAV,
];

const ROUTE_TITLES: Record<PageRoute, string> = {
  home: "GraphPilot",
  "guided-experiment": "Guided Experiment",
  "my-results": "My Results",
  discover: "Discover the Science",
  overview: "Overview",
  "graph-studio": "Graph Studio",
  "quantum-lab": "Quantum Lab",
  "ml-intelligence": "ML Intelligence",
  "benchmark-lab": "Benchmark Lab",
  "noise-lab": "Noise Lab",
};

export function AppShell({ children }: { children: React.ReactNode }) {
  const { mode, setMode, route, setRoute, health, statusLoading, statusError, refreshStatus } =
    useAppState();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [sysInfoOpen, setSysInfoOpen] = useState(false);
  // Collapsed by default in Guided Mode so newcomers are never overwhelmed
  const [researchToolsOpen, setResearchToolsOpen] = useState(false);

  const apiConnected = Boolean(health && !statusError);
  const mlReady = Boolean(health?.ml_ready);

  const navigate = (id: PageRoute) => {
    setRoute(id);
    setMobileOpen(false);
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileOpen ? "open" : ""}`} aria-label="Primary navigation">
        <div className="brand">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div className="brand-name">
              <Activity size={16} color="var(--accent-violet)" />
              GRAPHPILOT
            </div>
            {mobileOpen && (
              <button
                className="mobile-menu-btn"
                onClick={() => setMobileOpen(false)}
                aria-label="Close navigation"
              >
                <X size={16} />
              </button>
            )}
          </div>
          <div className="brand-sub">
            {mode === "guided" ? "Quantum Learning Studio" : "Quantum Research Workbench"}
          </div>
        </div>

        <nav className="nav-list">
          {mode === "guided" ? (
            <>
              {GUIDED_NAV.map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  className={`nav-item ${route === id ? "active" : ""}`}
                  onClick={() => navigate(id)}
                  aria-current={route === id ? "page" : undefined}
                >
                  <Icon size={16} />
                  <span>{label}</span>
                </button>
              ))}

              <div style={{ marginTop: 14, borderTop: "1px solid var(--border-subtle)", paddingTop: 10 }}>
                <button
                  className="research-toggle"
                  onClick={() => setResearchToolsOpen((o) => !o)}
                  aria-expanded={researchToolsOpen}
                >
                  <span>Research Tools</span>
                  {researchToolsOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                </button>
                {researchToolsOpen && (
                  <div className="nav-list" style={{ marginTop: 4 }}>
                    {ADVANCED_NAV.map(({ id, label, icon: Icon }) => (
                      <button
                        key={id}
                        className={`nav-item ${route === id ? "active" : ""}`}
                        onClick={() => navigate(id)}
                        aria-current={route === id ? "page" : undefined}
                      >
                        <Icon size={15} />
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            RESEARCH_NAV.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                className={`nav-item ${route === id ? "active" : ""}`}
                onClick={() => navigate(id)}
                aria-current={route === id ? "page" : undefined}
              >
                <Icon size={16} />
                <span>{label}</span>
              </button>
            ))
          )}
        </nav>

        <div className="sidebar-footer">
          <div className="mono">{mode === "guided" ? "Guided Mode" : "Research Mode"}</div>
          <div>Local simulation · Not QPU</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-btn"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={16} />
            </button>
            <h1 className="topbar-title">{ROUTE_TITLES[route]}</h1>
          </div>

          <div className="topbar-status">
            <div className="mode-switch" role="group" aria-label="Experience mode">
              <button
                className={mode === "guided" ? "active" : ""}
                aria-pressed={mode === "guided"}
                onClick={() => setMode("guided")}
              >
                Guided
              </button>
              <button
                className={mode === "research" ? "active" : ""}
                aria-pressed={mode === "research"}
                onClick={() => setMode("research")}
              >
                Research
              </button>
            </div>

            {statusLoading ? (
              <span className="badge">Connecting…</span>
            ) : apiConnected ? (
              <span className="badge badge-emerald">API Connected</span>
            ) : (
              <span className="badge badge-red">API Disconnected</span>
            )}

            <div className="sys-info-wrap">
              <button
                type="button"
                className="btn btn-sm"
                style={{ borderRadius: "999px", padding: "5px 8px" }}
                onClick={() => setSysInfoOpen((o) => !o)}
                aria-expanded={sysInfoOpen}
                aria-label="System information"
                title="System information"
              >
                <Info size={13} />
              </button>
              {sysInfoOpen && (
                <div className="sys-info-popover" role="dialog" aria-label="System information">
                  <div className="sys-info-row">
                    <span>Backend</span>
                    <strong style={{ color: "var(--text-strong)" }}>
                      {statusLoading ? "Connecting…" : apiConnected ? "Connected" : "Disconnected"}
                    </strong>
                  </div>
                  <div className="sys-info-row">
                    <span>ML Surrogate</span>
                    <span
                      className={`badge ${mlReady ? "badge-emerald" : "badge-amber"}`}
                      style={{ fontSize: "0.68rem" }}
                    >
                      {mlReady ? "ML Ready" : "ML Unavailable"}
                    </span>
                  </div>
                  {health?.loaded_model_name && (
                    <div className="sys-info-row">
                      <span>Model</span>
                      <span className="mono" style={{ fontSize: "0.7rem" }}>
                        {health.loaded_model_name}
                      </span>
                    </div>
                  )}
                  <div className="sys-info-row">
                    <span>Execution</span>
                    <span>Local Aer CPU</span>
                  </div>
                </div>
              )}
            </div>

            <button
              className="btn btn-sm"
              style={{ borderRadius: "999px", padding: "5px 8px" }}
              onClick={() => void refreshStatus()}
              disabled={statusLoading}
              aria-label="Refresh backend status"
              title="Refresh backend status"
            >
              <RefreshCw size={13} />
            </button>
          </div>
        </header>

        <main className="page-content">
          {statusError && (
            <div className="banner banner-error" role="alert">
              <span>
                <strong>Backend unavailable:</strong> {statusError} Start the local backend with{" "}
                <span className="mono">uvicorn graphpilot.api.main:app --host 127.0.0.1 --port 8000</span>.
              </span>
              <button className="btn btn-sm" onClick={() => void refreshStatus()}>
                Retry
              </button>
            </div>
          )}
          {children}
        </main>
      </div>
    </div>
  );
}
