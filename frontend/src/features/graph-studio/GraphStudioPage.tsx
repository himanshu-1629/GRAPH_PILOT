import { useEffect, useState } from "react";
import { ArrowRight, CheckCircle2, Plus, Sparkles, Trash2 } from "lucide-react";
import { api } from "../../api/client";
import { ApiClientError } from "../../api/errors";
import type {
  CanonicalEdge,
  GraphFamily,
  GraphRecordResponse,
  NodeId,
} from "../../api/schema";
import { useAppState } from "../../app/providers";
import { GraphCanvas } from "../../components/graphs/GraphCanvas";
import { canonicalToGraphInput, fmtNum, shortHash } from "../../utils/format";

const FAMILIES: { value: GraphFamily; label: string }[] = [
  { value: "path", label: "Path" },
  { value: "cycle", label: "Cycle" },
  { value: "erdos_renyi", label: "Erdős–Rényi" },
  { value: "watts_strogatz", label: "Watts–Strogatz" },
  { value: "barabasi_albert", label: "Barabási–Albert" },
  { value: "random_regular", label: "Random Regular" },
];

export function GraphStudioPage() {
  const {
    selectedGraph,
    setSelectedGraph,
    exactResult,
    setExactResult,
    setRoute,
  } = useAppState();

  const [templates, setTemplates] = useState<GraphRecordResponse[]>([]);
  const [templatesError, setTemplatesError] = useState<string | null>(null);

  const [family, setFamily] = useState<GraphFamily>("erdos_renyi");
  const [nNodes, setNNodes] = useState(6);
  const [seed, setSeed] = useState(42);
  const [probP, setProbP] = useState(0.5);
  const [wsK, setWsK] = useState(2);
  const [baM, setBaM] = useState(2);
  const [regD, setRegD] = useState(2);
  const [weighted, setWeighted] = useState(true);
  const [wLow, setWLow] = useState(0.5);
  const [wHigh, setWHigh] = useState(2.5);

  const [busy, setBusy] = useState(false);
  const [exactBusy, setExactBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);

  const [selectedNode, setSelectedNode] = useState<NodeId | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<CanonicalEdge | null>(null);

  // Local edge editor state
  const [editU, setEditU] = useState("0");
  const [editV, setEditV] = useState("1");
  const [editW, setEditW] = useState("1.0");

  useEffect(() => {
    const ctrl = new AbortController();
    api
      .getTemplates(ctrl.signal)
      .then((res) => setTemplates(res.templates))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setTemplatesError(
          err instanceof ApiClientError ? err.message : "Failed to load templates.",
        );
      });
    return () => ctrl.abort();
  }, []);

  const handleGenerate = async () => {
    setBusy(true);
    setError(null);
    setValidationMsg(null);
    try {
      const rec = await api.generateGraph({
        family,
        n_nodes: nNodes,
        seed,
        weighted,
        weight_low: wLow,
        weight_high: wHigh,
        p: family === "erdos_renyi" || family === "watts_strogatz" ? probP : null,
        k: family === "watts_strogatz" ? wsK : null,
        m: family === "barabasi_albert" ? baM : null,
        d: family === "random_regular" ? regD : null,
      });
      setSelectedGraph(rec, family);
      setSelectedNode(null);
      setSelectedEdge(null);
      setValidationMsg("Generated and validated through backend.");
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Graph generation failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleValidateEdited = async (nextEdges: { u: NodeId; v: NodeId; weight: number }[]) => {
    if (!selectedGraph) return;
    setBusy(true);
    setError(null);
    setValidationMsg(null);
    try {
      const res = await api.validateGraph({
        name: selectedGraph.graph.name,
        nodes: selectedGraph.graph.nodes,
        edges: nextEdges,
      });
      if (!res.valid || !res.graph || !res.descriptors || !res.graph_id) {
        setError(res.errors.join(" ") || "Graph validation failed.");
        return;
      }
      setSelectedGraph(
        {
          graph_id: res.graph_id,
          family: selectedGraph.family,
          seed: selectedGraph.seed,
          generation_config: selectedGraph.generation_config,
          graph: res.graph,
          descriptors: res.descriptors,
        },
        selectedGraph.family as GraphFamily | null,
      );
      setValidationMsg("Graph validated cleanly by POST /api/v1/graphs/validate.");
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Validation request failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleAddEdge = async () => {
    if (!selectedGraph) return;
    const raw = canonicalToGraphInput(selectedGraph.graph).edges.map((e) => ({
      u: e.u,
      v: e.v,
      weight: e.weight ?? 1.0,
    }));
    const uVal = selectedGraph.graph.nodes.find((n) => String(n) === editU.trim()) ?? Number(editU);
    const vVal = selectedGraph.graph.nodes.find((n) => String(n) === editV.trim()) ?? Number(editV);
    const wVal = Number(editW);
    await handleValidateEdited([...raw, { u: uVal, v: vVal, weight: wVal }]);
  };

  const handleRemoveEdge = async (edge: CanonicalEdge) => {
    if (!selectedGraph) return;
    const filtered = selectedGraph.graph.edges
      .filter((e) => !(e.u === edge.u && e.v === edge.v))
      .map((e) => ({
        u: selectedGraph.graph.nodes[e.u],
        v: selectedGraph.graph.nodes[e.v],
        weight: e.weight,
      }));
    setSelectedEdge(null);
    await handleValidateEdited(filtered);
  };

  const handleSolveExact = async () => {
    if (!selectedGraph) return;
    setExactBusy(true);
    setError(null);
    try {
      const res = await api.solveExactMaxCut(canonicalToGraphInput(selectedGraph.graph));
      setExactResult(res);
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Exact solver request failed.");
    } finally {
      setExactBusy(false);
    }
  };

  return (
    <div className="split-2">
      {/* Left panel: templates + generator */}
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-4)" }}>
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Built-In Templates</h2>
          </div>
          {templatesError && <div className="banner banner-error">{templatesError}</div>}
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {templates.map((tpl) => {
              const inferredFam: GraphFamily | null =
                tpl.graph.name === "path3"
                  ? "path"
                  : tpl.graph.name === "cycle4"
                    ? "cycle"
                    : null;
              return (
                <button
                  key={tpl.graph_id}
                  className={`btn btn-sm ${selectedGraph?.graph_id === tpl.graph_id ? "btn-primary" : ""}`}
                  onClick={() => {
                    setSelectedGraph(tpl, inferredFam);
                    setError(null);
                    setValidationMsg(`Loaded template '${tpl.graph.name}'.`);
                  }}
                >
                  {tpl.graph.name}
                </button>
              );
            })}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Graph Generator</h2>
          </div>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="gen-family">Family</label>
              <select
                id="gen-family"
                value={family}
                onChange={(e) => setFamily(e.target.value as GraphFamily)}
              >
                {FAMILIES.map((f) => (
                  <option key={f.value} value={f.value}>
                    {f.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="gen-nodes">Nodes (4–12)</label>
              <input
                id="gen-nodes"
                type="number"
                min={4}
                max={12}
                value={nNodes}
                onChange={(e) => setNNodes(Number(e.target.value))}
              />
            </div>
            <div className="field">
              <label htmlFor="gen-seed">Seed</label>
              <input
                id="gen-seed"
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
              />
            </div>

            {(family === "erdos_renyi" || family === "watts_strogatz") && (
              <div className="field">
                <label htmlFor="gen-p">Probability p</label>
                <input
                  id="gen-p"
                  type="number"
                  step={0.05}
                  min={0}
                  max={1}
                  value={probP}
                  onChange={(e) => setProbP(Number(e.target.value))}
                />
              </div>
            )}
            {family === "watts_strogatz" && (
              <div className="field">
                <label htmlFor="gen-k">Neighbors k (even)</label>
                <input
                  id="gen-k"
                  type="number"
                  step={2}
                  min={2}
                  max={Math.max(2, nNodes - 1)}
                  value={wsK}
                  onChange={(e) => setWsK(Number(e.target.value))}
                />
              </div>
            )}
            {family === "barabasi_albert" && (
              <div className="field">
                <label htmlFor="gen-m">Attachments m</label>
                <input
                  id="gen-m"
                  type="number"
                  min={1}
                  max={Math.max(1, nNodes - 1)}
                  value={baM}
                  onChange={(e) => setBaM(Number(e.target.value))}
                />
              </div>
            )}
            {family === "random_regular" && (
              <div className="field">
                <label htmlFor="gen-d">Degree d</label>
                <input
                  id="gen-d"
                  type="number"
                  min={0}
                  max={Math.max(0, nNodes - 1)}
                  value={regD}
                  onChange={(e) => setRegD(Number(e.target.value))}
                />
              </div>
            )}
          </div>

          <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 10 }}>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={weighted}
                onChange={(e) => setWeighted(e.target.checked)}
              />
              Weighted edges
            </label>
            {weighted && (
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="gen-wlow">Weight min</label>
                  <input
                    id="gen-wlow"
                    type="number"
                    step={0.1}
                    min={0.01}
                    value={wLow}
                    onChange={(e) => setWLow(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label htmlFor="gen-whigh">Weight max</label>
                  <input
                    id="gen-whigh"
                    type="number"
                    step={0.1}
                    min={0.01}
                    value={wHigh}
                    onChange={(e) => setWHigh(Number(e.target.value))}
                  />
                </div>
              </div>
            )}
            <button className="btn btn-primary" disabled={busy} onClick={() => void handleGenerate()}>
              <Sparkles size={14} /> {busy ? "Generating…" : "Generate Graph"}
            </button>
          </div>
        </section>
      </div>

      {/* Main area: canvas, descriptors, edge editor, exact Max-Cut */}
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-4)" }}>
        {error && (
          <div className="banner banner-error" role="alert">
            <span>{error}</span>
          </div>
        )}
        {validationMsg && (
          <div className="banner banner-emerald">
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <CheckCircle2 size={14} /> {validationMsg}
            </span>
          </div>
        )}

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Interactive Graph Canvas</h2>
              {selectedGraph && (
                <div className="mono" style={{ fontSize: "var(--text-xs)", color: "var(--text-muted)", marginTop: 4 }}>
                  {selectedGraph.graph.name} · ID {shortHash(selectedGraph.graph_id, 16)}
                </div>
              )}
            </div>
            {selectedGraph && (
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button className="btn btn-amber btn-sm" disabled={exactBusy} onClick={() => void handleSolveExact()}>
                  {exactBusy ? "Solving…" : "Compute Classical Exact"}
                </button>
                <button className="btn btn-primary btn-sm" onClick={() => setRoute("quantum-lab")}>
                  Continue to Quantum Lab <ArrowRight size={13} />
                </button>
              </div>
            )}
          </div>

          {!selectedGraph ? (
            <div className="empty-state">
              <p>Select a built-in template or generate a graph to inspect it.</p>
            </div>
          ) : (
            <>
              <GraphCanvas
                graph={selectedGraph.graph}
                partitionA={exactResult?.partition_a}
                partitionB={exactResult?.partition_b}
                cutEdges={exactResult?.cut_edges}
                selectedNode={selectedNode}
                selectedEdge={selectedEdge}
                onSelectNode={(n) => {
                  setSelectedNode(n);
                  setSelectedEdge(null);
                }}
                onSelectEdge={(e) => {
                  setSelectedEdge(e);
                  setSelectedNode(null);
                }}
              />
              {(selectedNode !== null || selectedEdge !== null) && (
                <div className="banner" style={{ marginTop: 12 }}>
                  {selectedNode !== null && (
                    <span className="mono">
                      Selected node <strong>{String(selectedNode)}</strong> → qubit{" "}
                      <strong>{selectedGraph.graph.node_to_qubit[String(selectedNode)]}</strong>
                    </span>
                  )}
                  {selectedEdge !== null && (
                    <span className="mono">
                      Selected edge ({selectedGraph.graph.nodes[selectedEdge.u]},{" "}
                      {selectedGraph.graph.nodes[selectedEdge.v]}) weight = {selectedEdge.weight.toFixed(4)}
                    </span>
                  )}
                </div>
              )}
            </>
          )}
        </section>

        {selectedGraph && (
          <>
            {exactResult && (
              <section className="panel" style={{ borderColor: "var(--accent-amber-border)" }}>
                <div className="panel-header">
                  <h3 className="panel-title" style={{ color: "var(--accent-amber)" }}>
                    Classical Exact Reference
                  </h3>
                  <span className="badge badge-amber">CLASSICAL EXACT REFERENCE</span>
                </div>
                <div className="grid-stats">
                  <div className="stat-card">
                    <span className="stat-label">Exact Optimal Cut</span>
                    <span className="stat-value">{fmtNum(exactResult.optimal_cut)}</span>
                    <span className="stat-sub">total weight {fmtNum(exactResult.total_weight)}</span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-label">Normalized Score</span>
                    <span className="stat-value">{fmtNum(exactResult.normalized_cut)}</span>
                    <span className="stat-sub">
                      {exactResult.normalized_cut === null ? "Undefined (no edges)" : "cut / total weight"}
                    </span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-label">Assignments Checked</span>
                    <span className="stat-value">{exactResult.assignments_checked}</span>
                    <span className="stat-sub">{exactResult.num_optimal_assignments} optimal</span>
                  </div>
                </div>
                <div className="mono" style={{ marginTop: 10, fontSize: "var(--text-xs)", color: "var(--text-secondary)" }}>
                  Partition A: [{exactResult.partition_a.join(", ")}] · Partition B: [{exactResult.partition_b.join(", ")}]
                </div>
              </section>
            )}

            <div className="grid-2">
              <section className="panel">
                <div className="panel-header">
                  <h3 className="panel-title">Graph Descriptors</h3>
                </div>
                <div className="table-wrap">
                  <table>
                    <tbody>
                      {[
                        ["Nodes", selectedGraph.descriptors.n_nodes],
                        ["Edges", selectedGraph.descriptors.n_edges],
                        ["Density", fmtNum(selectedGraph.descriptors.density)],
                        ["Mean degree", fmtNum(selectedGraph.descriptors.mean_degree)],
                        ["Degree variance", fmtNum(selectedGraph.descriptors.degree_variance)],
                        ["Clustering coeff.", fmtNum(selectedGraph.descriptors.clustering_coefficient)],
                        ["Components", selectedGraph.descriptors.n_components],
                        ["Weight min / max", `${fmtNum(selectedGraph.descriptors.min_weight)} / ${fmtNum(selectedGraph.descriptors.max_weight)}`],
                        ["Weight mean / std", `${fmtNum(selectedGraph.descriptors.mean_weight)} / ${fmtNum(selectedGraph.descriptors.std_weight)}`],
                        ["Total weight", fmtNum(selectedGraph.descriptors.total_weight)],
                      ].map(([label, val]) => (
                        <tr key={String(label)}>
                          <td style={{ color: "var(--text-secondary)" }}>{label}</td>
                          <td className="mono">{val}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="panel">
                <div className="panel-header">
                  <h3 className="panel-title">Edge Editor</h3>
                </div>
                <div style={{ display: "flex", gap: 6, marginBottom: 12, flexWrap: "wrap" }}>
                  <input
                    style={{ width: 62, background: "var(--bg-elevated)", border: "1px solid var(--border-default)", borderRadius: 4, padding: "5px 8px" }}
                    value={editU}
                    onChange={(e) => setEditU(e.target.value)}
                    aria-label="Edge node u"
                    placeholder="u"
                  />
                  <input
                    style={{ width: 62, background: "var(--bg-elevated)", border: "1px solid var(--border-default)", borderRadius: 4, padding: "5px 8px" }}
                    value={editV}
                    onChange={(e) => setEditV(e.target.value)}
                    aria-label="Edge node v"
                    placeholder="v"
                  />
                  <input
                    style={{ width: 82, background: "var(--bg-elevated)", border: "1px solid var(--border-default)", borderRadius: 4, padding: "5px 8px" }}
                    type="number"
                    step={0.1}
                    value={editW}
                    onChange={(e) => setEditW(e.target.value)}
                    aria-label="Edge weight"
                    placeholder="weight"
                  />
                  <button className="btn btn-sm" disabled={busy} onClick={() => void handleAddEdge()}>
                    <Plus size={13} /> Add &amp; Validate
                  </button>
                </div>
                <div className="table-wrap" style={{ maxHeight: 240, overflowY: "auto" }}>
                  <table>
                    <thead>
                      <tr>
                        <th>u</th>
                        <th>v</th>
                        <th>weight</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      {selectedGraph.graph.edges.length === 0 ? (
                        <tr>
                          <td colSpan={4} style={{ color: "var(--text-muted)" }}>
                            No edges in graph.
                          </td>
                        </tr>
                      ) : (
                        selectedGraph.graph.edges.map((e) => (
                          <tr key={`${e.u}-${e.v}`}>
                            <td className="mono">{String(selectedGraph.graph.nodes[e.u])}</td>
                            <td className="mono">{String(selectedGraph.graph.nodes[e.v])}</td>
                            <td className="mono">{e.weight.toFixed(4)}</td>
                            <td>
                              <button
                                className="btn btn-sm"
                                aria-label={`Remove edge ${e.u}-${e.v}`}
                                onClick={() => void handleRemoveEdge(e)}
                              >
                                <Trash2 size={12} />
                              </button>
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
