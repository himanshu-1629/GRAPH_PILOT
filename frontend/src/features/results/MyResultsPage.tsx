import { Compass } from "lucide-react";
import { useAppState } from "../../app/providers";
import { fmtNum } from "../../utils/format";

export function MyResultsPage() {
  const { sessionResults, setRoute } = useAppState();

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)" }}>
      <div className="banner">
        <span>
          <strong>Session-only results:</strong> GraphPilot does not use a database or save
          browser history across page reloads. Only real experiments run during this session
          appear below.
        </span>
      </div>

      {sessionResults.length === 0 ? (
        <section className="panel">
          <div className="empty-state">
            <h2 style={{ fontSize: "var(--text-lg)", color: "var(--text-primary)" }}>
              No experiments run in this session yet
            </h2>
            <p style={{ maxWidth: 460 }}>
              Complete a Guided Experiment or run QAOA in the Quantum Lab to see your real
              simulator results here.
            </p>
            <button className="btn btn-primary" onClick={() => setRoute("guided-experiment")}>
              <Compass size={15} /> Start a Guided Experiment
            </button>
          </div>
        </section>
      ) : (
        sessionResults.map((entry) => (
          <section key={entry.id} className="panel">
            <div className="panel-header">
              <div>
                <h3 style={{ fontSize: "var(--text-lg)", fontWeight: 600 }}>{entry.graphName}</h3>
                <span className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)" }}>
                  {new Date(entry.timestampIso).toLocaleTimeString()} · mode={entry.qaoa.mode}
                  {entry.qaoa.shots ? ` (${entry.qaoa.shots} shots)` : ""} · seed={entry.qaoa.seed}
                </span>
              </div>
              <span className="badge badge-emerald">
                {entry.qaoa.mode === "ideal" ? "Ideal Simulation" : "Sampled Simulation"}
              </span>
            </div>

            <div className="grid-stats">
              <div className="stat-card">
                <span className="stat-label">Best Expected QAOA Cut</span>
                <span className="stat-value">{fmtNum(entry.qaoa.best_expected_cut)}</span>
                <span className="stat-sub">average across outcomes</span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Selected Solution Cut</span>
                <span className="stat-value">{fmtNum(entry.qaoa.actual_selected_cut_value)}</span>
                <span className="stat-sub mono">bitstring "{entry.qaoa.selected_bitstring}"</span>
              </div>
              <div className="stat-card" style={{ borderColor: "var(--accent-amber-border)" }}>
                <span className="stat-label">Classical Exact Reference</span>
                <span className="stat-value">
                  {entry.exact ? fmtNum(entry.exact.optimal_cut) : fmtNum(entry.qaoa.exact_optimum_reference)}
                </span>
                <span className="stat-sub">brute-force reference</span>
              </div>
            </div>

            <details className="disclosure" style={{ marginTop: 14 }}>
              <summary>Show technical details</summary>
              <div className="disclosure-body" style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: "var(--text-sm)", lineHeight: 1.65 }}>
                <div>
                  Final parameters: <span className="math-formula-line" style={{ display: "inline", fontFamily: "var(--font-math)" }}>γ = {fmtNum(entry.qaoa.final_gammas[0], 6)}, β = {fmtNum(entry.qaoa.final_betas[0], 6)}</span>
                </div>
                <div>
                  Partition A: <span className="mono">[{entry.qaoa.partition_a.join(", ")}]</span> · Partition B: <span className="mono">[{entry.qaoa.partition_b.join(", ")}]</span>
                </div>
                <div>
                  Evaluations: <strong>{entry.qaoa.evaluation_count}</strong> · Circuit depth: <strong>{entry.qaoa.circuit_depth}</strong> · Optimizer converged: <strong>{String(entry.qaoa.optimizer_success)}</strong>
                </div>
              </div>
            </details>
          </section>
        ))
      )}
    </div>
  );
}
