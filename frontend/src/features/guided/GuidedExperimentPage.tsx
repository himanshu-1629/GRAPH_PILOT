import { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Brain, Play } from "lucide-react";
import { api } from "../../api/client";
import { ApiClientError } from "../../api/errors";
import type { CanonicalGraphResponse, GraphFamily, GraphRecordResponse, SimulationMode } from "../../api/schema";
import { useAppState } from "../../app/providers";
import { QaoaCircuitSvg } from "../../components/circuits/QaoaCircuitSvg";
import { GraphCanvas } from "../../components/graphs/GraphCanvas";
import {
  canonicalToGraphInput,
  fmtNum,
  generateDeterministicCandidates,
} from "../../utils/format";

const STEPS = [
  "Choose network",
  "Understand Max-Cut",
  "Run quantum",
  "Discover result",
  "AI prediction",
];

const GUIDED_TEMPLATE_ORDER = ["triangle", "path3", "cycle4", "weighted_diamond"];

const FRIENDLY_NAMES: Record<string, string> = {
  triangle: "Triangle",
  path3: "Path",
  cycle4: "Cycle",
  weighted_diamond: "Weighted Diamond",
};

const CIRCUIT_LAYERS = [
  { id: "h", label: "Hadamard", desc: "Puts every qubit into an equal superposition of 0 and 1." },
  { id: "cost", label: "Cost (RZZ)", desc: "Marks connections with phase rotations controlled by γ." },
  { id: "mixer", label: "Mixer (RX)", desc: "Explores neighboring candidate splits controlled by β." },
  { id: "measure", label: "Measurement", desc: "Reads out candidate bitstrings to compute the cut score." },
] as const;

function MiniGraphIcon({ graph }: { graph: CanonicalGraphResponse }) {
  const n = graph.nodes.length;
  const cx = 44;
  const cy = 32;
  const r = 21;
  const pts = graph.nodes.map((_, i) => {
    const a = (2 * Math.PI * i) / Math.max(1, n) - Math.PI / 2;
    return { x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) };
  });
  return (
    <svg viewBox="0 0 88 64" width={88} height={64} aria-hidden="true">
      {graph.edges.map((e) => (
        <line key={`${e.u}-${e.v}`} x1={pts[e.u].x} y1={pts[e.u].y} x2={pts[e.v].x} y2={pts[e.v].y} stroke="#a99cd4" strokeWidth={2} />
      ))}
      {pts.map((p, i) => (
        <circle key={i} cx={p.x} cy={p.y} r={5.5} fill="#f0ebff" stroke="#36cfc9" strokeWidth={1.8} />
      ))}
    </svg>
  );
}

export function GuidedExperimentPage() {
  const {
    health,
    selectedGraph,
    setSelectedGraph,
    exactResult,
    setExactResult,
    qaoaResult,
    setQaoaResult,
    mlResult,
    setMlResult,
    recordSessionResult,
    setRoute,
  } = useAppState();

  const [step, setStep] = useState(0);
  const [templates, setTemplates] = useState<GraphRecordResponse[]>([]);
  const [loadingTpl, setLoadingTpl] = useState(true);
  const [tplError, setTplError] = useState<string | null>(null);

  // Interactive Step 2 local learning partition (node index -> 0 or 1)
  const [localGroups, setLocalGroups] = useState<Record<string, 0 | 1>>({});
  const [activeLayer, setActiveLayer] = useState<string>("h");

  const [simMode, setSimMode] = useState<SimulationMode>("ideal");
  const [shots, setShots] = useState(1024);
  const [seed, setSeed] = useState(42);
  const [maxiter, setMaxiter] = useState(30);

  const [runningQaoa, setRunningQaoa] = useState(false);
  const [runningMl, setRunningMl] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoadingTpl(true);
    api
      .getTemplates(ctrl.signal)
      .then((res) => {
        const filtered = GUIDED_TEMPLATE_ORDER.map((name) =>
          res.templates.find((t) => t.graph.name === name),
        ).filter((t): t is GraphRecordResponse => Boolean(t));
        setTemplates(filtered);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setTplError(err instanceof ApiClientError ? err.message : "Could not load graph templates.");
      })
      .finally(() => setLoadingTpl(false));
    return () => ctrl.abort();
  }, []);

  const chooseTemplate = (tpl: GraphRecordResponse) => {
    const fam: GraphFamily | null =
      tpl.graph.name === "path3" ? "path" : tpl.graph.name === "cycle4" ? "cycle" : null;
    setSelectedGraph(tpl, fam);
    const initial: Record<string, 0 | 1> = {};
    tpl.graph.nodes.forEach((n, idx) => {
      initial[String(n)] = idx % 2 === 0 ? 0 : 1;
    });
    setLocalGroups(initial);
    setActionError(null);
  };

  const toggleNodeGroup = (node: number | string) => {
    const key = String(node);
    setLocalGroups((prev) => ({
      ...prev,
      [key]: prev[key] === 1 ? 0 : 1,
    }));
  };

  const localPartA = selectedGraph
    ? selectedGraph.graph.nodes.filter((n) => (localGroups[String(n)] ?? 0) === 0)
    : [];
  const localPartB = selectedGraph
    ? selectedGraph.graph.nodes.filter((n) => (localGroups[String(n)] ?? 0) === 1)
    : [];
  const localCutWeight = selectedGraph
    ? selectedGraph.graph.edges.reduce((acc, e) => {
        const ga = localGroups[String(selectedGraph.graph.nodes[e.u])] ?? 0;
        const gb = localGroups[String(selectedGraph.graph.nodes[e.v])] ?? 0;
        return ga !== gb ? acc + e.weight : acc;
      }, 0)
    : 0;

  const handleRunQuantum = async () => {
    if (!selectedGraph) return;
    setRunningQaoa(true);
    setActionError(null);
    try {
      const input = canonicalToGraphInput(selectedGraph.graph);
      const [qaoa, exact] = await Promise.all([
        api.optimizeQaoa({
          graph: input,
          p: 1,
          mode: simMode,
          shots: simMode === "sampled" ? shots : null,
          seed,
          maxiter,
        }),
        api.solveExactMaxCut(input),
      ]);
      setQaoaResult(qaoa);
      setExactResult(exact);
      recordSessionResult(selectedGraph, qaoa, exact);
      setStep(3);
    } catch (err) {
      setActionError(err instanceof ApiClientError ? err.message : "Quantum simulation failed.");
    } finally {
      setRunningQaoa(false);
    }
  };

  const handleRunMl = async () => {
    if (!selectedGraph) return;
    setRunningMl(true);
    setActionError(null);
    try {
      const fam: GraphFamily =
        selectedGraph.graph.name === "path3"
          ? "path"
          : selectedGraph.graph.name === "cycle4"
            ? "cycle"
            : "erdos_renyi";
      const candidates = generateDeterministicCandidates(16, 42);
      const res = await api.rankCandidates({
        graph: canonicalToGraphInput(selectedGraph.graph),
        graph_family: fam,
        p: 1,
        candidates,
      });
      setMlResult(res);
    } catch (err) {
      setActionError(err instanceof ApiClientError ? err.message : "ML ranking failed.");
    } finally {
      setRunningMl(false);
    }
  };

  const activeQaoa = selectedGraph && qaoaResult?.graph_id === selectedGraph.graph_id ? qaoaResult : null;
  const activeExact = selectedGraph && exactResult?.graph_id === selectedGraph.graph_id ? exactResult : null;
  const activeMl = selectedGraph && mlResult?.graph_id === selectedGraph.graph_id ? mlResult : null;
  const layerInfo = CIRCUIT_LAYERS.find((l) => l.id === activeLayer) ?? CIRCUIT_LAYERS[0];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)", maxWidth: 980, margin: "0 auto", width: "100%" }}>
      <nav className="stepper" style={{ gridTemplateColumns: "repeat(5, minmax(0, 1fr))" }} aria-label="Guided experiment progress">
        {STEPS.map((label, idx) => (
          <button
            key={label}
            className={`step-pill ${step === idx ? "active" : step > idx ? "done" : ""}`}
            onClick={() => setStep(idx)}
            disabled={idx >= 1 && !selectedGraph}
          >
            <span className="step-pill-num">0{idx + 1}</span>
            <span className="step-pill-label">{label}</span>
          </button>
        ))}
      </nav>

      {actionError && (
        <div className="banner banner-error" role="alert">
          <span>{actionError}</span>
        </div>
      )}

      {/* STEP 1 — Choose a network */}
      {step === 0 && (
        <section className="panel" style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <div>
            <h2 style={{ fontSize: "var(--text-xl)", fontWeight: 700 }}>Choose a network</h2>
            <p style={{ color: "var(--text-secondary)", marginTop: 4 }}>
              A graph is a set of points connected by lines. Pick one to explore.
            </p>
          </div>
          {tplError && <div className="banner banner-error">{tplError}</div>}
          {loadingTpl ? (
            <div className="skeleton" style={{ height: 130 }} />
          ) : (
            <div className="template-card-grid">
              {templates.map((tpl) => {
                const isSel = selectedGraph?.graph_id === tpl.graph_id;
                return (
                  <button
                    key={tpl.graph_id}
                    className={`template-card ${isSel ? "selected" : ""}`}
                    style={{ alignItems: "center", textAlign: "center" }}
                    onClick={() => chooseTemplate(tpl)}
                  >
                    <MiniGraphIcon graph={tpl.graph} />
                    <strong>{FRIENDLY_NAMES[tpl.graph.name] ?? tpl.graph.name}</strong>
                    <span className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)" }}>
                      {tpl.graph.n_nodes} points · {tpl.graph.n_edges} links
                    </span>
                  </button>
                );
              })}
            </div>
          )}
          <div style={{ display: "flex", justifyContent: "flex-end" }}>
            <button
              className="btn btn-primary"
              style={{ borderRadius: "999px" }}
              disabled={!selectedGraph}
              onClick={() => setStep(1)}
            >
              Next: Understand Max-Cut <ArrowRight size={14} />
            </button>
          </div>
        </section>
      )}

      {/* STEP 2 — Interactive Max-Cut learning */}
      {step === 1 && selectedGraph && (
        <section className="panel" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div>
            <h2 style={{ fontSize: "var(--text-xl)", fontWeight: 700 }}>Understand Max-Cut</h2>
            <p style={{ color: "var(--text-secondary)", marginTop: 4 }}>
              Click any point below to move it between the two groups. Crossing links count toward the cut.
            </p>
          </div>
          <GraphCanvas
            graph={selectedGraph.graph}
            partitionA={localPartA}
            partitionB={localPartB}
            onSelectNode={toggleNodeGroup}
            height={300}
          />
          <div className="banner" style={{ alignItems: "center" }}>
            <span>
              Your interactive preview cut:{" "}
              <strong className="mono" style={{ fontSize: "var(--text-lg)", color: "var(--text-strong)" }}>
                {fmtNum(localCutWeight, 2)}
              </strong>{" "}
              <span style={{ color: "var(--text-muted)", fontSize: "var(--text-xs)" }}>
                (learning preview — not a quantum simulation)
              </span>
            </span>
          </div>
          <details className="disclosure">
            <summary>Why does this matter?</summary>
            <div className="disclosure-body">
              Max-Cut means dividing points into two groups so that the total weight of connections
              between groups is as large as possible. Real-world scheduling, clustering, and circuit
              design problems share this structure.
            </div>
          </details>
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <button className="btn" onClick={() => setStep(0)}><ArrowLeft size={14} /> Back</button>
            <button className="btn btn-primary" style={{ borderRadius: "999px" }} onClick={() => setStep(2)}>
              Next: Run Quantum Experiment <ArrowRight size={14} />
            </button>
          </div>
        </section>
      )}

      {/* STEP 3 — Progressive circuit layers & run QAOA */}
      {step === 2 && selectedGraph && (
        <section className="panel" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div>
            <h2 style={{ fontSize: "var(--text-xl)", fontWeight: 700 }}>Run the quantum experiment</h2>
            <p style={{ color: "var(--text-secondary)", marginTop: 4 }}>
              QAOA is a hybrid algorithm in which a classical optimizer adjusts the parameters of a quantum circuit.
            </p>
          </div>
          <div className="layer-tabs" role="tablist" aria-label="QAOA circuit layers">
            {CIRCUIT_LAYERS.map((l) => (
              <button
                key={l.id}
                role="tab"
                aria-selected={activeLayer === l.id}
                className={`layer-tab ${activeLayer === l.id ? "active" : ""}`}
                onClick={() => setActiveLayer(l.id)}
              >
                {l.label}
              </button>
            ))}
          </div>
          <p style={{ fontSize: "var(--text-sm)", color: "var(--text-secondary)" }}>
            <strong>{layerInfo.label}:</strong> {layerInfo.desc}
          </p>
          <QaoaCircuitSvg graph={selectedGraph.graph} />
          <details className="disclosure">
            <summary>Advanced experiment settings</summary>
            <div className="disclosure-body">
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="gw-mode">Simulation mode</label>
                  <select id="gw-mode" value={simMode} onChange={(e) => setSimMode(e.target.value as SimulationMode)}>
                    <option value="ideal">Ideal (exact expectation)</option>
                    <option value="sampled">Sampled (finite shots)</option>
                  </select>
                </div>
                {simMode === "sampled" && (
                  <div className="field">
                    <label htmlFor="gw-shots">Shots</label>
                    <input id="gw-shots" type="number" min={128} max={8192} value={shots} onChange={(e) => setShots(Number(e.target.value))} />
                  </div>
                )}
                <div className="field">
                  <label htmlFor="gw-seed">Seed</label>
                  <input id="gw-seed" type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label htmlFor="gw-maxiter">Optimizer limit</label>
                  <input id="gw-maxiter" type="number" min={1} max={100} value={maxiter} onChange={(e) => setMaxiter(Number(e.target.value))} />
                </div>
              </div>
            </div>
          </details>
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <button className="btn" onClick={() => setStep(1)}><ArrowLeft size={14} /> Back</button>
            <button
              className="btn btn-primary"
              style={{ borderRadius: "999px" }}
              disabled={runningQaoa || selectedGraph.graph.n_edges === 0}
              onClick={() => void handleRunQuantum()}
            >
              <Play size={14} /> {runningQaoa ? "Running simulation…" : "Run QAOA"}
            </button>
          </div>
        </section>
      )}

      {/* STEP 4 — Discover the result */}
      {step === 3 && selectedGraph && (
        <section className="panel" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div>
            <h2 style={{ fontSize: "var(--text-xl)", fontWeight: 700 }}>Discover the result</h2>
            <p style={{ color: "var(--text-secondary)", marginTop: 4 }}>
              Three distinct results are shown separately so simulation and classical brute force are never mixed.
            </p>
          </div>
          {!activeQaoa ? (
            <div className="empty-state">
              <p>Run QAOA in Step 3 to see real simulator results here.</p>
              <button className="btn btn-primary" onClick={() => setStep(2)}>Go to Step 3</button>
            </div>
          ) : (
            <>
              <div className="grid-stats">
                <div className="stat-card">
                  <span className="stat-label">QAOA Expected Cut</span>
                  <span className="stat-value">{fmtNum(activeQaoa.best_expected_cut)}</span>
                  <span className="stat-sub">average across outcomes ({activeQaoa.mode})</span>
                </div>
                <div className="stat-card">
                  <span className="stat-label">Selected Solution</span>
                  <span className="stat-value">{fmtNum(activeQaoa.actual_selected_cut_value)}</span>
                  <span className="stat-sub mono">bitstring "{activeQaoa.selected_bitstring}"</span>
                </div>
                <div className="stat-card">
                  <span className="stat-label">Classical Exact Reference</span>
                  <span className="stat-value">{fmtNum(activeExact?.optimal_cut ?? activeQaoa.exact_optimum_reference)}</span>
                  <span className="stat-sub">brute-force (small graphs only)</span>
                </div>
              </div>
              <GraphCanvas
                graph={selectedGraph.graph}
                partitionA={activeQaoa.partition_a}
                partitionB={activeQaoa.partition_b}
                height={290}
              />
            </>
          )}
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <button className="btn" onClick={() => setStep(2)}><ArrowLeft size={14} /> Back</button>
            <button className="btn btn-primary" style={{ borderRadius: "999px" }} onClick={() => setStep(4)}>
              Next: Explore AI Prediction <ArrowRight size={14} />
            </button>
          </div>
        </section>
      )}

      {/* STEP 5 — Discover machine learning */}
      {step === 4 && selectedGraph && (
        <section className="panel" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div>
            <h2 style={{ fontSize: "var(--text-xl)", fontWeight: 700 }}>Discover machine learning</h2>
            <p style={{ color: "var(--text-secondary)", marginTop: 4 }}>
              GraphPilot's trained ML model studies previous simulation experiments to estimate which parameter settings may perform well.
            </p>
          </div>
          <div className="banner banner-amber">
            <span>
              <strong>PREDICTED — NOT SIMULATOR EVALUATED:</strong> An AI prediction is an estimate,
              not proof that a setting performed well in a quantum simulation.
            </span>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
            <button
              className="btn btn-amber"
              style={{ borderRadius: "999px" }}
              disabled={!health?.ml_ready || runningMl || selectedGraph.graph.n_edges === 0}
              onClick={() => void handleRunMl()}
            >
              <Brain size={15} /> {runningMl ? "Ranking…" : "Rank candidate settings"}
            </button>
            <button className="btn" style={{ borderRadius: "999px" }} onClick={() => setRoute("ml-intelligence")}>
              Open full ML workspace
            </button>
          </div>
          {activeMl && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Candidate</th>
                    <th>Predicted Score</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {activeMl.ranked_candidates.slice(0, 6).map((c) => (
                    <tr key={c.candidate_id}>
                      <td className="mono">#{c.rank}</td>
                      <td className="mono">{c.candidate_id}</td>
                      <td className="mono">{fmtNum(c.predicted_normalized_expected_cut, 4)}</td>
                      <td><span className="badge badge-amber">Predicted only</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <button className="btn" onClick={() => setStep(3)}><ArrowLeft size={14} /> Back</button>
            <button className="btn btn-primary" style={{ borderRadius: "999px" }} onClick={() => setStep(0)}>
              Start another experiment
            </button>
          </div>
        </section>
      )}
    </div>
  );
}
