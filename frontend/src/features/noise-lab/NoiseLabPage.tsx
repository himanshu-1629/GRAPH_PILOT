import { useEffect, useState } from "react";
import { Play } from "lucide-react";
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
import type {
  NoiseCompareResponse,
  NoiseProfileName,
  NoiseProfileResponse,
} from "../../api/schema";
import { useAppState } from "../../app/providers";
import { QuantumConceptPanel } from "../../components/common/QuantumConceptPanel";
import { canonicalToGraphInput, fmtNum, fmtPct, shortHash } from "../../utils/format";

export function NoiseLabPage() {
  const { selectedGraph, qaoaResult, setRoute } = useAppState();
  const [profiles, setProfiles] = useState<NoiseProfileResponse[]>([]);
  const [profile, setProfile] = useState<NoiseProfileName>("moderate");
  const [gamma, setGamma] = useState<number>(qaoaResult?.final_gammas[0] ?? 0.7);
  const [beta, setBeta] = useState<number>(qaoaResult?.final_betas[0] ?? 0.4);
  const [shots, setShots] = useState<number>(2048);
  const [seed, setSeed] = useState<number>(42);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<NoiseCompareResponse | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    api
      .getNoiseProfiles(ctrl.signal)
      .then((res) => setProfiles(res.profiles))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof ApiClientError ? err.message : "Failed to load noise profiles.");
      });
    return () => ctrl.abort();
  }, []);

  if (!selectedGraph) {
    return (
      <section className="panel">
        <div className="empty-state">
          <p>Select or generate a graph in Graph Studio to run a controlled noise comparison.</p>
          <button className="btn btn-primary" onClick={() => setRoute("graph-studio")}>
            Open Graph Studio
          </button>
        </div>
      </section>
    );
  }

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.compareNoise({
        graph: canonicalToGraphInput(selectedGraph.graph),
        p: 1,
        gamma,
        beta,
        profile,
        shots,
        seed,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Noise comparison failed.");
    } finally {
      setRunning(false);
    }
  };

  const activeResult = result && result.graph_id === selectedGraph.graph_id ? result : null;
  const condKeys = [
    "ideal_statevector",
    "ideal_sampled",
    "gate_noise_only",
    "readout_noise_only",
    "combined_noise",
  ] as const;

  const cutChartData = activeResult
    ? condKeys.map((k) => {
        const c = activeResult.conditions[k];
        const norm = k === "ideal_statevector" ? c.normalized_expected_cut : c.estimated_normalized_cut;
        return {
          condition: k.replace(/_/g, " "),
          normCut: Number((norm ?? 0).toFixed(4)),
          optProbPct: Number(((c.optimal_measurement_probability ?? 0) * 100).toFixed(2)),
          degradPct: Number(((c.relative_degradation ?? 0) * 100).toFixed(2)),
        };
      })
    : [];

  const histData = activeResult
    ? Object.entries(activeResult.conditions.combined_noise?.top_distribution ?? {})
        .slice(0, 10)
        .map(([bitstring, prob]) => ({ bitstring, prob: Number(prob.toFixed(4)) }))
    : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)" }}>
      <div className="banner banner-amber">
        <span>
          <strong>SIMULATED NOISE — NOT PHYSICAL HARDWARE:</strong>{" "}
          All profiles below are <strong>ILLUSTRATIVE ERROR PROFILES</strong> executed locally in Qiskit Aer.
          They are not calibrations from any physical quantum processor.
        </span>
      </div>
      <QuantumConceptPanel
        title="Why do quantum circuits experience errors?"
        explanation="Gate depolarizing noise models imperfect quantum operations that gradually mix the state toward noise. Readout noise models measurement bit flips (0 ↔ 1). Gate 9 keeps γ and β fixed so differences isolate noise impact."
        math="Readout: P(1|0) = P(0|1) = p_readout · Basis: [rz (virtual), sx, x, cx]"
      />

      <div className="split-2">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Noise Comparison Controls</h2>
          </div>
          <div className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)", marginBottom: 12 }}>
            {selectedGraph.graph.name} · {selectedGraph.graph.n_nodes} nodes · ID {shortHash(selectedGraph.graph_id, 10)}
          </div>
          <div className="form-grid" style={{ gridTemplateColumns: "1fr" }}>
            <div className="field">
              <label htmlFor="noise-profile">Illustrative Error Profile</label>
              <select
                id="noise-profile"
                value={profile}
                onChange={(e) => setProfile(e.target.value as NoiseProfileName)}
              >
                {profiles.map((p) => (
                  <option key={p.name} value={p.name}>
                    {p.name} (1q={p.p_1q_depolarizing}, 2q={p.p_2q_depolarizing}, ro={p.p_readout_bit_flip})
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="noise-gamma">Fixed γ (held constant across 5 conditions)</label>
              <input id="noise-gamma" type="number" step={0.05} value={gamma} onChange={(e) => setGamma(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="noise-beta">Fixed β (held constant across 5 conditions)</label>
              <input id="noise-beta" type="number" step={0.05} value={beta} onChange={(e) => setBeta(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="noise-shots">Shots (128–8192)</label>
              <input id="noise-shots" type="number" min={128} max={8192} value={shots} onChange={(e) => setShots(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="noise-seed">Simulator Seed</label>
              <input id="noise-seed" type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
            </div>
          </div>
          <button
            className="btn btn-primary"
            style={{ width: "100%", marginTop: 14 }}
            disabled={running || selectedGraph.graph.n_edges === 0}
            onClick={() => void handleRun()}
          >
            <Play size={14} /> {running ? "Simulating 5 Conditions…" : "Run Noise Comparison"}
          </button>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Ideal vs Noisy Normalized Cut</h2>
            <span className="badge badge-amber">ILLUSTRATIVE ERROR PROFILE</span>
          </div>
          {error && (
            <div className="banner banner-error" role="alert">
              <span>{error}</span>
            </div>
          )}
          {!activeResult ? (
            <div className="empty-state">
              <p>Run the controlled comparison to inspect gate, readout, and combined noise degradation.</p>
            </div>
          ) : (
            <>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cutChartData} margin={{ top: 10, right: 16, left: 0, bottom: 26 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                    <XAxis dataKey="condition" tick={{ fill: "#756b91", fontSize: 10 }} interval={0} angle={-12} textAnchor="end" />
                    <YAxis domain={[0, 1]} tick={{ fill: "#756b91", fontSize: 11 }} />
                    <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                    <Bar dataKey="normCut" fill="#36cfc9" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)", marginTop: 8 }}>
                Basis: [{activeResult.transpilation.basis_gates.join(", ")}] · Depth: {activeResult.transpilation.depth} · Gates: {JSON.stringify(activeResult.transpilation.gate_counts)}
              </div>
            </>
          )}
        </section>
      </div>

      {activeResult && (
        <>
          <div className="grid-2">
            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Relative Degradation (%) vs Ideal</h3>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cutChartData.slice(1)} margin={{ top: 10, right: 16, left: 0, bottom: 26 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                    <XAxis dataKey="condition" tick={{ fill: "#756b91", fontSize: 10 }} interval={0} angle={-12} textAnchor="end" />
                    <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                    <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                    <Bar dataKey="degradPct" name="Degradation %" fill="#f5be70" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Combined-Noise Bitstring Histogram</h3>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={histData} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                    <XAxis dataKey="bitstring" tick={{ fill: "#756b91", fontSize: 10, fontFamily: "monospace" }} />
                    <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                    <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                    <Bar dataKey="prob" fill="#9271e8" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="panel">
            <div className="panel-header">
              <h3 className="panel-title">Controlled 5-Condition Results Table</h3>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Mode</th>
                    <th>Norm. Cut</th>
                    <th>Opt. Prob.</th>
                    <th>Rel. Degrad.</th>
                    <th>Noisy Ops Matched</th>
                  </tr>
                </thead>
                <tbody>
                  {condKeys.map((k) => {
                    const c = activeResult.conditions[k];
                    const norm = k === "ideal_statevector" ? c.normalized_expected_cut : c.estimated_normalized_cut;
                    return (
                      <tr key={k}>
                        <td className="mono">{k}</td>
                        <td className="mono">{c.simulator_mode}</td>
                        <td className="mono">{fmtNum(norm)}</td>
                        <td className="mono">{fmtPct(c.optimal_measurement_probability)}</td>
                        <td className="mono">{k === "ideal_statevector" ? "0.00%" : fmtPct(c.relative_degradation)}</td>
                        <td className="mono">{c.noise_instructions_matched_in_circuit?.join(", ") || "none"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
