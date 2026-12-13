import { lazy, Suspense } from "react";
import { ArrowRight, BookOpen, Compass } from "lucide-react";
import { useAppState } from "../../app/providers";
import { QuantumJourneyBar } from "../../components/common/QuantumJourneyBar";

const LazyQuantumNetwork3D = lazy(
  () => import("../../components/graphs/QuantumNetwork3D"),
);

function NetworkLoadingFallback() {
  return (
    <div
      style={{
        height: "360px",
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

export function HomePage() {
  const { setRoute } = useAppState();

  return (
    <div className="v3-page">
      {/* Split Immersive Hero */}
      <section className="v3-hero" aria-label="Welcome to GraphPilot">
        <div className="v3-hero-copy">
          <span className="v3-overline">Enter the Quantum Experience</span>
          <h2 className="v3-headline">Explore beyond classical computing.</h2>
          <p className="v3-subhead">
            Discover how quantum circuits and machine learning work together to explore
            optimization problems.
          </p>

          <div className="v3-hero-actions">
            <button
              type="button"
              className="btn btn-primary v3-cta-primary"
              onClick={() => setRoute("guided-experiment")}
            >
              <Compass size={17} /> Start exploring <ArrowRight size={15} />
            </button>
            <button
              type="button"
              className="btn v3-cta-secondary"
              onClick={() => setRoute("discover")}
            >
              <BookOpen size={15} /> Discover how it works
            </button>
          </div>

          <span className="v3-hero-meta">
            Approximately 3 minutes · No prior quantum knowledge required
          </span>
        </div>

        <div className="v3-hero-visual">
          <div className="v3-spatial-frame">
            <Suspense fallback={<NetworkLoadingFallback />}>
              <LazyQuantumNetwork3D height="clamp(300px, 38vw, 410px)" />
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
      <section className="v3-highlight" aria-label="Key research finding">
        <div className="v3-highlight-top">
          <div>
            <span className="v3-overline" style={{ fontSize: "0.68rem" }}>
              Research Highlight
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
            Evaluated on 60 fresh graphs (zero overlap with training data) across 3 paired seeds
            and 6 graph families. Each method received an identical cap of 8 real local Qiskit/Aer
            p=1 circuit evaluations. Exact brute-force optima were used only afterward for scoring.
          </div>
        </details>
      </section>

      <p className="v3-footnote">
        Local CPU simulation via Qiskit &amp; Qiskit Aer — not a physical quantum processor.
      </p>
    </div>
  );
}
