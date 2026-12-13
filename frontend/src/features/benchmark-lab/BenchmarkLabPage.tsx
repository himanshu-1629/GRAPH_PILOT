import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../api/client";
import { ApiClientError } from "../../api/errors";
import type { Gate6BenchmarkSummaryResponse } from "../../api/schema";
import { downloadTextFile, fmtNum, fmtPct, shortHash } from "../../utils/format";

export function BenchmarkLabPage() {
  const [data, setData] = useState<Gate6BenchmarkSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    api
      .getGate6Summary(ctrl.signal)
      .then(setData)
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(
          err instanceof ApiClientError ? err.message : "Failed to load Gate 6 benchmark data.",
        );
      })
      .finally(() => setLoading(false));
    return () => ctrl.abort();
  }, []);

  if (loading) {
    return (
      <section className="panel">
        <div className="skeleton" style={{ width: "40%", marginBottom: 12 }} />
        <div className="skeleton" style={{ width: "100%", height: 180 }} />
      </section>
    );
  }

  if (error || !data) {
    return (
      <section className="panel">
        <div className="banner banner-error" role="alert">
          <span>{error ?? "Gate 6 benchmark data is unavailable."}</span>
        </div>
      </section>
    );
  }

  const methodChart = data.summary_by_method.map((m) => ({
    method: m.method,
    normCut: Number(m.mean_best_normalized_expected_cut.toFixed(4)),
    gap: Number(m.mean_normalized_optimality_gap.toFixed(4)),
    successPct: Number((m.success_rate * 100).toFixed(2)),
    evals: m.mean_evaluations,
    simMs: Number((m.mean_simulator_seconds * 1000).toFixed(2)),
    infMs: Number((m.mean_inference_seconds * 1000).toFixed(2)),
  }));

  const familyChart = Object.entries(data.per_family)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([family, stats]) => ({
      family,
      ml: Number((stats.ml_guided_top8?.mean_best_normalized_expected_cut ?? 0).toFixed(4)),
      random: Number((stats.random_top8?.mean_best_normalized_expected_cut ?? 0).toFixed(4)),
      cobyla: Number((stats.cobyla_budget8?.mean_best_normalized_expected_cut ?? 0).toFixed(4)),
    }));

  const pairedChart = data.paired_comparisons.map((c) => ({
    comparison: c.comparison,
    meanDiff: Number(c.mean_diff.toFixed(5)),
    ciLow: Number(c.ci95_low.toFixed(5)),
    ciHigh: Number(c.ci95_high.toFixed(5)),
  }));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)" }}>
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Gate 6 Fair Equal-Budget Benchmark (Read-Only)</h2>
            <div className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)", marginTop: 4 }}>
              Frozen model: {data.frozen_model_name} ({shortHash(data.frozen_model_sha256, 16)}) · {data.n_unique_graphs} fresh graphs (overlap={data.overlap_with_gate5_count}) · seeds [{data.trial_seeds.join(", ")}] · budget={data.budget_per_method}
            </div>
          </div>
          <button
            className="btn btn-sm"
            onClick={() =>
              downloadTextFile(
                "gate6_benchmark_summary.json",
                JSON.stringify(data, null, 2),
                "application/json",
              )
            }
          >
            <Download size={13} /> Export JSON
          </button>
        </div>
        <div className="banner banner-amber">
          <p>
            <strong>Honest Experimental Conclusion:</strong> {data.conclusion}
          </p>
        </div>
      </section>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Mean Best Normalized Expected Cut</h3>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={methodChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                <XAxis dataKey="method" tick={{ fill: "#756b91", fontSize: 11 }} />
                <YAxis domain={[0.5, 0.7]} tick={{ fill: "#756b91", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                <Bar dataKey="normCut" fill="#9271e8" radius={[6, 6, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Mean Normalized Optimality Gap (Lower Better)</h3>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={methodChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                <XAxis dataKey="method" tick={{ fill: "#756b91", fontSize: 11 }} />
                <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                <Bar dataKey="gap" fill="#ff9dad" radius={[6, 6, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Per-Family Performance (Weighted Cycle Weakness Highlighted)</h3>
        </div>
        <div className="chart-box">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={familyChart}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
              <XAxis dataKey="family" tick={{ fill: "#756b91", fontSize: 11 }} />
              <YAxis domain={[0.45, 0.72]} tick={{ fill: "#756b91", fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
              <Legend />
              <Bar dataKey="ml" name="ML-Guided Top-8" fill="#9271e8" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="random" name="Random Top-8" fill="#36cfc9" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="cobyla" name="COBYLA (8)" fill="#f5be70" radius={[4, 4, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Paired Mean Differences (n=60 Graphs)</h3>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pairedChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                <XAxis dataKey="comparison" tick={{ fill: "#756b91", fontSize: 11 }} />
                <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                <ReferenceLine y={0} stroke="#756b91" strokeDasharray="4 4" />
                <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                <Bar dataKey="meanDiff" name="Mean Diff" fill="#78d8b0" radius={[6, 6, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Runtime &amp; ML Inference Overhead (ms / trial)</h3>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={methodChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                <XAxis dataKey="method" tick={{ fill: "#756b91", fontSize: 11 }} />
                <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                <Legend />
                <Bar dataKey="simMs" stackId="a" name="Simulator ms" fill="#36cfc9" isAnimationActive={false} />
                <Bar dataKey="infMs" stackId="a" name="ML Inference ms" fill="#9271e8" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Paired Statistical Evidence (95% Bootstrap CI &amp; Wilcoxon)</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Comparison</th>
                <th>Mean Diff</th>
                <th>95% Bootstrap CI</th>
                <th>Wins / Ties / Losses</th>
                <th>Wilcoxon p</th>
              </tr>
            </thead>
            <tbody>
              {data.paired_comparisons.map((c) => (
                <tr key={c.comparison}>
                  <td className="mono">{c.comparison}</td>
                  <td className="mono">{c.mean_diff >= 0 ? "+" : ""}{fmtNum(c.mean_diff, 5)}</td>
                  <td className="mono">[{fmtNum(c.ci95_low, 5)}, {fmtNum(c.ci95_high, 5)}]</td>
                  <td className="mono">{c.wins} / {c.ties} / {c.losses}</td>
                  <td className="mono">{fmtNum(c.wilcoxon_p_value, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Method Summary Table</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>Trials</th>
                <th>Mean Cut</th>
                <th>Median Cut</th>
                <th>Opt. Gap</th>
                <th>Success Rate</th>
                <th>Mean Evals (Total)</th>
              </tr>
            </thead>
            <tbody>
              {data.summary_by_method.map((m) => (
                <tr key={m.method}>
                  <td className="mono">{m.method}</td>
                  <td className="mono">{m.n_trials}</td>
                  <td className="mono">{fmtNum(m.mean_best_normalized_expected_cut)}</td>
                  <td className="mono">{fmtNum(m.median_best_normalized_expected_cut)}</td>
                  <td className="mono">{fmtNum(m.mean_normalized_optimality_gap)}</td>
                  <td className="mono">{fmtPct(m.success_rate)}</td>
                  <td className="mono">{m.mean_evaluations.toFixed(2)} ({m.total_evaluations})</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
