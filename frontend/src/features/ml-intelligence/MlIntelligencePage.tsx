import { useState } from "react";
import { Brain, Download } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import { ApiClientError } from "../../api/errors";
import type { GraphFamily } from "../../api/schema";
import { useAppState } from "../../app/providers";
import { QuantumConceptPanel } from "../../components/common/QuantumConceptPanel";
import {
  canonicalToGraphInput,
  downloadTextFile,
  fmtMs,
  fmtNum,
  generateDeterministicCandidates,
  generateDeterministicP2Candidates,
  shortHash,
} from "../../utils/format";

const FAMILIES: GraphFamily[] = [
  "path",
  "cycle",
  "erdos_renyi",
  "watts_strogatz",
  "barabasi_albert",
  "random_regular",
];

export function MlIntelligencePage() {
  const {
    health,
    meta,
    selectedGraph,
    selectedFamily,
    mlResult,
    setMlResult,
    setRoute,
  } = useAppState();

  const [qaoaDepth, setQaoaDepth] = useState<1 | 2>(1);
  const [familyOverride, setFamilyOverride] = useState<GraphFamily>(
    selectedFamily ?? "cycle",
  );
  const [candidateCount, setCandidateCount] = useState(32);
  const [candidateSeed, setCandidateSeed] = useState(42);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!health?.ml_ready) {
    return (
      <section className="panel">
        <div className="banner banner-amber" role="alert">
          <div>
            <strong>ML Surrogate Unavailable:</strong>{" "}
            {health?.ml_diagnostic ?? "The frozen Gate 5 model is not loaded on the backend."}
          </div>
        </div>
      </section>
    );
  }

  if (!selectedGraph) {
    return (
      <section className="panel">
        <div className="empty-state">
          <p>Select or generate a graph in Graph Studio to rank QAOA parameter candidates.</p>
          <button className="btn btn-primary" onClick={() => setRoute("graph-studio")}>
            Open Graph Studio
          </button>
        </div>
      </section>
    );
  }

  const effectiveFamily = selectedFamily ?? familyOverride;
  const activeResult = mlResult && mlResult.graph_id === selectedGraph.graph_id ? mlResult : null;

  const handleRank = async () => {
    setBusy(true);
    setError(null);
    try {
      const candidates =
        qaoaDepth === 2
          ? generateDeterministicP2Candidates(candidateCount, candidateSeed)
          : generateDeterministicCandidates(candidateCount, candidateSeed);
      const res = await api.rankCandidates({
        graph: canonicalToGraphInput(selectedGraph.graph),
        graph_family: effectiveFamily,
        p: qaoaDepth,
        candidates,
      });
      setMlResult(res);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "ML candidate ranking failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleExportCsv = () => {
    if (!activeResult) return;
    const header = "rank,candidate_id,gamma_scaled,gamma,beta,predicted_normalized_expected_cut,is_prediction,simulator_evaluated\n";
    const body = activeResult.ranked_candidates
      .map(
        (c) =>
          `${c.rank},${c.candidate_id},${c.gamma_scaled},${c.gamma},${c.beta},${c.predicted_normalized_expected_cut},${c.is_prediction},${c.simulator_evaluated}`,
      )
      .join("\n");
    downloadTextFile(`ml_rankings_${activeResult.graph_id.slice(0, 8)}.csv`, header + body, "text/csv");
  };

  const chartData = activeResult
    ? activeResult.ranked_candidates.slice(0, 16).map((c) => ({
        rank: `#${c.rank}`,
        score: Number(c.predicted_normalized_expected_cut.toFixed(4)),
      }))
    : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)" }}>
      <div className="banner banner-amber">
        <span>
          <strong>PREDICTED — NOT SIMULATOR EVALUATED:</strong>{" "}
          Scores on this page are offline predictions from the frozen Gate 5 ExtraTrees surrogate.
          Ranking candidates does <strong>not</strong> execute any QAOA circuit.
        </span>
      </div>
      <QuantumConceptPanel
        title="What does our ML model predict?"
        explanation="Previous QAOA simulations → Training dataset (1,920 evaluations) → Frozen ExtraTrees model → Candidate ranking. It estimates which (γ_scaled, β) pairs may perform well, without running a quantum circuit."
        math="target = simulated_normalized_expected_cut = expected_cut / total_edge_weight"
      />

      <div className="split-2">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Candidate Ranking Input</h2>
          </div>
          <div className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)", marginBottom: 12 }}>
            {selectedGraph.graph.name} · {selectedGraph.graph.n_nodes} nodes · {selectedGraph.graph.n_edges} edges
          </div>
          <div className="form-grid" style={{ gridTemplateColumns: "1fr" }}>
            <div className="field">
              <label htmlFor="ml-depth">Surrogate Model Depth (p)</label>
              <select
                id="ml-depth"
                value={qaoaDepth}
                onChange={(e) => setQaoaDepth(Number(e.target.value) === 2 ? 2 : 1)}
              >
                <option value={1}>p = 1 (ExtraTrees Gate 5 · 2D)</option>
                <option value={2} disabled={!health.ml_p2_ready}>
                  p = 2 (ExtraTrees Gate 10 · 4D){health.ml_p2_ready ? "" : " — unavailable"}
                </option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="ml-family">Graph Family (Encoder Feature)</label>
              <select
                id="ml-family"
                value={effectiveFamily}
                disabled={Boolean(selectedFamily)}
                onChange={(e) => setFamilyOverride(e.target.value as GraphFamily)}
              >
                {FAMILIES.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="ml-count">Deterministic Halton Candidates (1–256)</label>
              <input
                id="ml-count"
                type="number"
                min={1}
                max={256}
                value={candidateCount}
                onChange={(e) => setCandidateCount(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label htmlFor="ml-seed">Candidate Seed</label>
              <input
                id="ml-seed"
                type="number"
                value={candidateSeed}
                onChange={(e) => setCandidateSeed(Number(e.target.value))}
              />
            </div>
          </div>

          <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 8 }}>
            <button
              className="btn btn-amber"
              disabled={busy || selectedGraph.graph.n_edges === 0}
              onClick={() => void handleRank()}
            >
              <Brain size={14} /> {busy ? "Ranking…" : "Rank Candidates (Frozen ML)"}
            </button>
            {activeResult && (
              <button className="btn btn-sm" onClick={handleExportCsv}>
                <Download size={13} /> Download Ranked CSV
              </button>
            )}
          </div>

          <div style={{ marginTop: 16, borderTop: "1px solid var(--border-subtle)", paddingTop: 12, fontSize: "var(--text-xs)", color: "var(--text-secondary)" }}>
            <div className="mono">
              Model: {qaoaDepth === 2 ? (health.loaded_p2_model_name ?? "extra_trees_p2") : health.loaded_model_name}
            </div>
            <div className="mono">
              SHA-256: {shortHash(qaoaDepth === 2 ? health.loaded_p2_model_sha256 : health.loaded_model_sha256, 20)}
            </div>
            <div className="mono">
              Feature schema: {qaoaDepth === 2 ? "2.0.0 (18 numeric + family)" : `${meta?.ml_feature_schema_version ?? "1.0.0"} (17 numeric + family)`}
            </div>
            <div style={{ marginTop: 6 }}>
              Trained on {meta?.gate5_training_summary?.n_unique_graphs ?? "N/A"} graphs /{" "}
              {meta?.gate5_training_summary?.n_evaluations ?? "N/A"} real ideal evaluations.
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Predicted Score Ranking (Top 16)</h2>
            <span className="badge badge-amber">is_prediction=true · simulator_evaluated=false</span>
          </div>
          {error && (
            <div className="banner banner-error" role="alert">
              <span>{error}</span>
            </div>
          )}
          {!activeResult ? (
            <div className="empty-state">
              <p>Click "Rank Candidates" to score a deterministic Halton(2, 3) pool using the frozen model.</p>
            </div>
          ) : (
            <>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                    <XAxis dataKey="rank" tick={{ fill: "#756b91", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#756b91", fontSize: 11 }} domain={[0, 1]} />
                    <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                    <Bar dataKey="score" fill="#9271e8" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="mono" style={{ marginTop: 8, fontSize: "var(--text-xs)", color: "var(--text-muted)" }}>
                Inference time: {fmtMs(activeResult.inference_duration_seconds)} · {activeResult.n_candidates} candidates ranked
              </div>
            </>
          )}
        </section>
      </div>

      {activeResult && (
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Ranked Candidates Table</h3>
          </div>
          <div className="table-wrap" style={{ maxHeight: 360, overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Candidate ID</th>
                  <th>γ_scaled</th>
                  <th>γ (actual)</th>
                  <th>β</th>
                  <th>Predicted Norm. Exp. Cut</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {activeResult.ranked_candidates.map((c) => (
                  <tr key={c.candidate_id}>
                    <td className="mono">#{c.rank}</td>
                    <td className="mono">{c.candidate_id}</td>
                    <td className="mono">{fmtNum(c.gamma_scaled)}</td>
                    <td className="mono">{fmtNum(c.gamma)}</td>
                    <td className="mono">{fmtNum(c.beta)}</td>
                    <td className="mono" style={{ color: c.rank === 1 ? "var(--accent-amber)" : undefined, fontWeight: c.rank === 1 ? 600 : 400 }}>
                      {fmtNum(c.predicted_normalized_expected_cut, 6)}
                    </td>
                    <td>
                      <span className="badge badge-amber">Predicted only</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
