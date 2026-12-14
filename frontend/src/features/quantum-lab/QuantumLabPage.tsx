import { useState } from "react";
import { Play, RotateCcw } from "lucide-react";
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
import type { SimulationMode } from "../../api/schema";
import { useAppState } from "../../app/providers";
import { QaoaCircuitSvg } from "../../components/circuits/QaoaCircuitSvg";
import { QuantumConceptPanel } from "../../components/common/QuantumConceptPanel";
import { GraphCanvas } from "../../components/graphs/GraphCanvas";
import { canonicalToGraphInput, fmtMs, fmtNum, shortHash } from "../../utils/format";

export function QuantumLabPage() {
  const {
    selectedGraph,
    qaoaResult,
    setQaoaResult,
    exactResult,
    setExactResult,
    recordSessionResult,
    setRoute,
  } = useAppState();

  const [qaoaDepth, setQaoaDepth] = useState<1 | 2>(1);
  const [mode, setMode] = useState<SimulationMode>("ideal");
  const [shots, setShots] = useState(1024);
  const [seed, setSeed] = useState(42);
  const [maxiter, setMaxiter] = useState(40);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!selectedGraph) {
    return (
      <section className="panel">
        <div className="empty-state">
          <p>No graph is currently selected. Choose or generate a graph in Graph Studio first.</p>
          <button className="btn btn-primary" onClick={() => setRoute("graph-studio")}>
            Open Graph Studio
          </button>
        </div>
      </section>
    );
  }

  const graphInput = canonicalToGraphInput(selectedGraph.graph);
  const noEdges = selectedGraph.graph.n_edges === 0;

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.optimizeQaoa({
        graph: graphInput,
        p: qaoaDepth,
        mode,
        shots: mode === "sampled" ? shots : null,
        seed,
        maxiter,
      });
      setQaoaResult(res);
      recordSessionResult(selectedGraph, res, exactResult);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "QAOA optimization failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleLoadExact = async () => {
    setError(null);
    try {
      const res = await api.solveExactMaxCut(graphInput);
      setExactResult(res);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Exact solver failed.");
    }
  };

  const activeQaoa = qaoaResult && qaoaResult.graph_id === selectedGraph.graph_id ? qaoaResult : null;
  const distData = activeQaoa
    ? Object.entries(activeQaoa.top_distribution)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10)
        .map(([bitstring, prob]) => ({ bitstring, prob: Number(prob.toFixed(4)) }))
    : [];

  const comparisonData = activeQaoa
    ? [
        { name: "Expected QAOA Cut", value: Number(activeQaoa.best_expected_cut.toFixed(4)) },
        { name: "Selected Bitstring Cut", value: Number(activeQaoa.actual_selected_cut_value.toFixed(4)) },
        ...(activeQaoa.exact_optimum_reference !== null
          ? [{ name: "Exact Classical Opt", value: Number(activeQaoa.exact_optimum_reference.toFixed(4)) }]
          : exactResult
            ? [{ name: "Exact Classical Opt", value: Number(exactResult.optimal_cut.toFixed(4)) }]
            : []),
      ]
    : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)" }}>
      <div className="split-2">
        {/* Configuration */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Run Configuration</h2>
            <span className="badge">p={qaoaDepth}</span>
          </div>
          <div style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)", marginBottom: 12 }} className="mono">
            {selectedGraph.graph.name} · {selectedGraph.graph.n_nodes} nodes · {selectedGraph.graph.n_edges} edges · ID {shortHash(selectedGraph.graph_id, 10)}
          </div>

          <div className="form-grid" style={{ gridTemplateColumns: "1fr" }}>
            <div className="field">
              <label htmlFor="qaoa-depth">QAOA Depth (p)</label>
              <select
                id="qaoa-depth"
                value={qaoaDepth}
                onChange={(e) => setQaoaDepth(Number(e.target.value) === 2 ? 2 : 1)}
              >
                <option value={1}>p = 1 (2 parameters: γ₁, β₁)</option>
                <option value={2}>p = 2 (4 parameters: γ₁, β₁, γ₂, β₂)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="qaoa-mode">Simulation Mode</label>
              <select
                id="qaoa-mode"
                value={mode}
                onChange={(e) => setMode(e.target.value as SimulationMode)}
              >
                <option value="ideal">Ideal (exact statevector expectation)</option>
                <option value="sampled">Sampled (Qiskit Aer finite shots)</option>
              </select>
            </div>
            {mode === "sampled" && (
              <div className="field">
                <label htmlFor="qaoa-shots">Shots (128–8192)</label>
                <input
                  id="qaoa-shots"
                  type="number"
                  min={128}
                  max={8192}
                  value={shots}
                  onChange={(e) => setShots(Number(e.target.value))}
                />
              </div>
            )}
            <div className="field">
              <label htmlFor="qaoa-seed">Random / Simulator Seed</label>
              <input
                id="qaoa-seed"
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label htmlFor="qaoa-maxiter">COBYLA Max Iterations (1–100)</label>
              <input
                id="qaoa-maxiter"
                type="number"
                min={1}
                max={100}
                value={maxiter}
                onChange={(e) => setMaxiter(Number(e.target.value))}
              />
            </div>
          </div>

          <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 8 }}>
            <button
              className="btn btn-primary"
              disabled={running || noEdges}
              onClick={() => void handleRun()}
            >
              <Play size={14} /> {running ? "Simulating…" : "Run QAOA Optimization"}
            </button>
            <button className="btn btn-sm" onClick={() => void handleLoadExact()}>
              Refresh Classical Exact Reference
            </button>
            {activeQaoa && (
              <button className="btn btn-sm" onClick={() => setQaoaResult(null)}>
                <RotateCcw size={13} /> Clear Result
              </button>
            )}
            {noEdges && (
              <div className="banner banner-amber">
                <span>Edge-less graph: add at least one edge in Graph Studio to run QAOA.</span>
              </div>
            )}
          </div>

          <div style={{ marginTop: 14, fontSize: "var(--text-xs)", color: "var(--text-muted)", lineHeight: 1.5 }}>
            <strong>Mode note:</strong> Ideal mode computes exact statevector expectation without measurement noise.
            Sampled mode runs Qiskit Aer finite-shot sampling with declared shots and seed. Neither is physical QPU execution.
          </div>
        </section>

        {/* Logical circuit schematic */}
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Logical p={qaoaDepth} QAOA Circuit Schematic</h2>
            <span className="badge badge-emerald">Not hardware-transpiled</span>
          </div>
          <QaoaCircuitSvg
            graph={selectedGraph.graph}
            p={activeQaoa ? (activeQaoa.p === 2 ? 2 : 1) : qaoaDepth}
            gammas={activeQaoa?.final_gammas}
            betas={activeQaoa?.final_betas}
          />
          {activeQaoa && (
            <div className="mono" style={{ marginTop: 10, fontSize: "var(--text-xs)", color: "var(--text-secondary)" }}>
              Circuit depth: {activeQaoa.circuit_depth} · Gates: {JSON.stringify(activeQaoa.gate_counts)} · Qubits: {selectedGraph.graph.n_nodes} · p={activeQaoa.p}
            </div>
          )}
          <div style={{ marginTop: 14 }}>
            <QuantumConceptPanel
              title="Understand the QAOA Circuit"
              explanation="Hadamard (H) creates an equal superposition over all candidate splits. The cyan RZZ cost layer encodes the Max-Cut edge weights using γ. The violet RX mixer layer explores neighboring splits using β."
              math="U_C(γ) = exp(−iγ Ĉ) with Ĉ = ½ Σ w_uv (I − Z_u Z_v) · U_B(β) = exp(−iβ Σ X_u)"
            />
          </div>
        </section>
      </div>

      {error && (
        <div className="banner banner-error" role="alert">
          <span>{error}</span>
        </div>
      )}

      {!activeQaoa ? (
        <section className="panel">
          <div className="empty-state">
            <p>Configure mode, seed, and COBYLA budget, then run QAOA to view simulator results.</p>
          </div>
        </section>
      ) : (
        <>
          {/* Distinct result panels */}
          <div className="grid-stats">
            <div className="stat-card" style={{ borderColor: "var(--accent-emerald-border)" }}>
              <span className="stat-label">Best Expected QAOA Cut</span>
              <span className="stat-value">{fmtNum(activeQaoa.best_expected_cut)}</span>
              <span className="stat-sub">norm: {fmtNum(activeQaoa.normalized_expected_cut)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Selected Bitstring Cut</span>
              <span className="stat-value">{fmtNum(activeQaoa.actual_selected_cut_value)}</span>
              <span className="stat-sub mono">"{activeQaoa.selected_bitstring}" → [{activeQaoa.decoded_assignment.join(",")}]</span>
            </div>
            <div className="stat-card" style={{ borderColor: "var(--accent-amber-border)" }}>
              <span className="stat-label">Classical Exact Reference</span>
              <span className="stat-value">{fmtNum(activeQaoa.exact_optimum_reference)}</span>
              <span className="stat-sub">brute-force reference only</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Approx. Ratio (Expected)</span>
              <span className="stat-value">{fmtNum(activeQaoa.expected_approximation_ratio)}</span>
              <span className="stat-sub">selected: {fmtNum(activeQaoa.selected_solution_approximation_ratio)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Optimizer Status</span>
              <span className="stat-value" style={{ fontSize: "var(--text-lg)" }}>
                {activeQaoa.optimizer_success ? "Converged" : "Stopped at cap"}
              </span>
              <span className="stat-sub mono">{activeQaoa.evaluation_count} evals · {fmtMs(activeQaoa.execution_duration_seconds)}</span>
            </div>
          </div>

          <div className="grid-2">
            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Selected Partition (QAOA Candidate)</h3>
                <span className="badge badge-emerald">{activeQaoa.mode === "ideal" ? "IDEAL STATEVECTOR" : `SAMPLED · ${activeQaoa.shots} SHOTS`}</span>
              </div>
              <GraphCanvas
                graph={selectedGraph.graph}
                partitionA={activeQaoa.partition_a}
                partitionB={activeQaoa.partition_b}
                height={300}
              />
              <div className="mono" style={{ marginTop: 10, fontSize: "var(--text-xs)", color: "var(--text-secondary)" }}>
                Final γ = {fmtNum(activeQaoa.final_gammas[0], 6)} · Final β = {fmtNum(activeQaoa.final_betas[0], 6)} · Seed = {activeQaoa.seed}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">Expected vs Selected vs Exact</h3>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparisonData} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                    <XAxis dataKey="name" tick={{ fill: "#756b91", fontSize: 11 }} />
                    <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                    <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                    <Bar dataKey="value" fill="#48bb91" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="panel">
            <div className="panel-header">
              <h3 className="panel-title">Top Output Bitstring Distribution</h3>
            </div>
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={distData} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e4ddf5" />
                  <XAxis dataKey="bitstring" tick={{ fill: "#756b91", fontSize: 11, fontFamily: "monospace" }} />
                  <YAxis tick={{ fill: "#756b91", fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "rgba(255,252,255,0.96)", border: "1px solid #d4c8f0", color: "#392d57", borderRadius: 8 }} />
                  <Bar dataKey="prob" fill="#9271e8" radius={[6, 6, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
