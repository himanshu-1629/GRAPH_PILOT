import { lazy, Suspense, useEffect, useState } from "react";
import { ArrowRight, Cpu, Network } from "lucide-react";
import { api } from "../../api/client";
import type { Gate6BenchmarkSummaryResponse } from "../../api/schema";
import { useAppState } from "../../app/providers";
import { QuantumJourneyBar } from "../../components/common/QuantumJourneyBar";
import { shortHash } from "../../utils/format";

const LazyQuantumNetwork3D = lazy(
  () => import("../../components/graphs/QuantumNetwork3D"),
);

function NetworkLoadingFallback() {
  return (
    <div
      style={{
        height: "340px",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        color: "var(--text-muted)",
        fontSize: "var(--text-xs)",
      }}
    >
      Loading 3D quantum network…
    </div>
  );
}

export function OverviewPage() {
  const { health, meta, statusLoading, setRoute } = useAppState();
  const [bench, setBench] = useState<Gate6BenchmarkSummaryResponse | null>(null);
  const [benchLoading, setBenchLoading] = useState(true);

  useEffect(() => {
    const ctrl = new AbortController();
    setBenchLoading(true);
    api
      .getGate6Summary(ctrl.signal)
      .then(setBench)
      .catch(() => {
        // Non-blocking on Overview; full error diagnostics live in Benchmark Lab.
      })
      .finally(() => setBenchLoading(false));
    return () => ctrl.abort();
  }, []);

  const totalBenchEvals = bench
    ? bench.summary_by_method.reduce((acc, m) => acc + m.total_evaluations, 0)
    : null;

  return (
    <div className="v3-page">
      {/* Balanced Split Hero */}
      <section className="v3-hero" aria-label="Research Overview">
        <div className="v3-hero-copy">
          <span className="v3-overline">Quantum Research Workbench</span>
          <h2 className="v3-headline">Explore beyond classical computing.</h2>
          <p className="v3-subhead">
            A hybrid quantum-classical workbench for Max-Cut optimization, ML parameter ranking,
            equal-budget benchmarking, and controlled Aer noise experiments.
          </p>

          <div className="v3-hero-actions">
            <button
              type="button"
              className="btn btn-primary v3-cta-primary"
              onClick={() => setRoute("quantum-lab")}
            >
              <Cpu size={16} /> Open Quantum Lab <ArrowRight size={15} />
            </button>
            <button
              type="button"
              className="btn v3-cta-secondary"
              onClick={() => setRoute("graph-studio")}
            >
              <Network size={15} /> Graph Studio
            </button>
          </div>
        </div>

        <div className="v3-hero-visual">
          <div className="v3-spatial-frame">
            <Suspense fallback={<NetworkLoadingFallback />}>
              <LazyQuantumNetwork3D height="clamp(290px, 34vw, 380px)" />
            </Suspense>
          </div>
          <span className="v3-spatial-caption">
            Explore a network. Discover how optimization works.{" "}
            <span style={{ color: "var(--text-muted)" }}>(Conceptual 3D illustration)</span>
          </span>
        </div>
      </section>

      {/* Single Horizontal Exploration Journey */}
      <QuantumJourneyBar />

      {/* One Compact Research Highlight */}
      <section className="v3-highlight" aria-label="Key benchmark finding">
        <div className="v3-highlight-top">
          <div>
            <span className="v3-overline" style={{ fontSize: "0.68rem" }}>
              Gate 6 Finding
            </span>
            <h3 className="v3-highlight-question">
              Does machine learning improve QAOA parameter selection?
            </h3>
            <p className="v3-highlight-finding">
              Our benchmark found that ML-guided selection did not demonstrate a statistically
              reliable overall improvement over random selection.
            </p>
          </div>
          <button
            type="button"
            className="btn v3-cta-secondary"
            style={{ whiteSpace: "nowrap" }}
            onClick={() => setRoute("benchmark-lab")}
          >
            Explore the experimental evidence <ArrowRight size={14} />
          </button>
        </div>

        <details className="disclosure">
          <summary>View methodology</summary>
          <div className="disclosure-body">
            Paired equal-budget comparison across 60 fresh graphs (zero overlap with Gate 5),
            3 trial seeds, and 6 families. ML-guided Top-8, Random Top-8, and random-start COBYLA
            each had a hard cap of 8 real local Qiskit/Aer p=1 evaluations.
          </div>
        </details>

        {/* Optional collapsed Research Snapshot */}
        <details className="disclosure" style={{ marginTop: 4 }}>
          <summary>Research snapshot</summary>
          <div className="disclosure-body">
            <div className="v3-snapshot-grid">
              <div className="v3-snapshot-item">
                <span className="v3-snapshot-label">Gate 5 training graphs</span>
                <span className="v3-snapshot-val">
                  {statusLoading ? "…" : (meta?.gate5_training_summary?.n_unique_graphs ?? "N/A")}
                </span>
              </div>
              <div className="v3-snapshot-item">
                <span className="v3-snapshot-label">Training evaluations</span>
                <span className="v3-snapshot-val">
                  {statusLoading ? "…" : (meta?.gate5_training_summary?.n_evaluations ?? "N/A")}
                </span>
              </div>
              <div className="v3-snapshot-item">
                <span className="v3-snapshot-label">Gate 6 fresh graphs</span>
                <span className="v3-snapshot-val">
                  {benchLoading ? "…" : (bench?.n_unique_graphs ?? "N/A")}
                </span>
              </div>
              <div className="v3-snapshot-item">
                <span className="v3-snapshot-label">Benchmark evaluations</span>
                <span className="v3-snapshot-val">
                  {benchLoading ? "…" : (totalBenchEvals ?? "N/A")}
                </span>
              </div>
              <div className="v3-snapshot-item">
                <span className="v3-snapshot-label">Frozen ML model</span>
                <span className="v3-snapshot-val">
                  {health?.loaded_model_name ?? "Unavailable"}
                </span>
                <span className="mono" style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                  {health?.ml_ready ? `SHA ${shortHash(health.loaded_model_sha256, 10)}` : "Not loaded"}
                </span>
              </div>
              <div className="v3-snapshot-item">
                <span className="v3-snapshot-label">Supported depth</span>
                <span className="v3-snapshot-val">
                  {meta ? `p=${meta.supported_qaoa_depths.join(", ")}` : "N/A"}
                </span>
              </div>
            </div>
          </div>
        </details>
      </section>

      <p className="v3-footnote">
        Local CPU simulation via Qiskit &amp; Qiskit Aer — not a physical quantum processor.
      </p>
    </div>
  );
}
