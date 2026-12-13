import { ArrowRight } from "lucide-react";
import { useAppState, type PageRoute } from "../../app/providers";

interface Topic {
  id: string;
  title: string;
  plain: string;
  analogy: string;
  technical: string;
  ctaLabel: string;
  route: PageRoute;
}

const TOPICS: Topic[] = [
  {
    id: "graph",
    title: "1. What is a graph?",
    plain: "A graph is a collection of points (nodes) connected by lines (edges). Edges can also have weights that show how strong each connection is.",
    analogy: "Think of a group of friends where a line connects two people who know each other.",
    technical: "GraphPilot models simple undirected graphs G = (V, E) with strictly positive finite weights w_uv > 0 and a deterministic sorted node-to-qubit mapping 0..n−1.",
    ctaLabel: "Try Graph Studio",
    route: "graph-studio",
  },
  {
    id: "maxcut",
    title: "2. What is the Max-Cut problem?",
    plain: "Max-Cut asks how to divide the points into two groups so that as many connections as possible (or as much total weight as possible) cross between the two groups.",
    analogy: "Imagine splitting a team into two sides for a game so the most pairs of rivals end up facing each other across the net.",
    technical: "Objective (maximize): C(x) = Σ_{(u,v)∈E} w_uv · 1[x_u ≠ x_v], with binary labels x_u ∈ {0, 1}.",
    ctaLabel: "Start Guided Experiment",
    route: "guided-experiment",
  },
  {
    id: "quantum",
    title: "3. What is quantum computing?",
    plain: "Quantum computers use qubits that can exist in combinations (superpositions) of 0 and 1, allowing circuits to explore probability distributions over many solutions at once.",
    analogy: "Instead of checking one maze path at a time, interference patterns help nudge probability toward better paths.",
    technical: "GraphPilot runs local CPU simulation via Qiskit 2.6.3 and Qiskit Aer 0.18.4 — it has NOT executed on a physical QPU.",
    ctaLabel: "Open Quantum Lab",
    route: "quantum-lab",
  },
  {
    id: "qaoa",
    title: "4. What is QAOA?",
    plain: "QAOA (Quantum Approximate Optimization Algorithm) is a hybrid recipe: a quantum circuit evaluates candidate splits while a classical optimizer adjusts the circuit's knobs to improve the average score.",
    analogy: "Think of tuning two radio dials while listening to a score meter that tells you how clear the signal gets.",
    technical: "Initial state |+⟩^{⊗n}, cost separator U_C(γ) = exp(−iγĈ) implemented via RZZ(−γ·w_uv), mixer U_B(β) = exp(−iβB̂) via RX(2β), depth p = 1.",
    ctaLabel: "Run QAOA in Quantum Lab",
    route: "quantum-lab",
  },
  {
    id: "gamma-beta",
    title: "5. How do gamma (γ) and beta (β) work?",
    plain: "Gamma and beta are two numbers that control the QAOA circuit. Gamma reacts to the graph's connections; beta mixes probabilities between different candidate splits.",
    analogy: "Gamma asks 'how strongly should we score the connections?' Beta asks 'how far should we explore new combinations?'",
    technical: "To compare graphs with different edge scales, GraphPilot also uses γ_scaled = γ · mean_edge_weight ∈ [0, 2π] and β ∈ [0, π].",
    ctaLabel: "Explore Parameters",
    route: "ml-intelligence",
  },
  {
    id: "ml",
    title: "6. What does our ML model learn?",
    plain: "Our machine-learning model studied 1,920 real QAOA simulations across 60 graphs to estimate which (γ, β) settings might score well on a brand-new graph.",
    analogy: "Like an experienced coach who guesses which playbook looks promising before running a full scrimmage.",
    technical: "A frozen ExtraTreesRegressor (R² = 0.8584 offline on held-out graphs) predicts simulated_normalized_expected_cut. Predictions are never treated as simulator-evaluated scores.",
    ctaLabel: "Try ML Intelligence",
    route: "ml-intelligence",
  },
  {
    id: "noise",
    title: "7. What is quantum noise?",
    plain: "Real quantum gates and measurements occasionally make mistakes. Gate noise scrambles the quantum state slightly; readout noise flips a measured 0 into a 1 (or vice versa).",
    analogy: "Like reading a scoreboard through foggy glasses while someone occasionally bumps your elbow.",
    technical: "Gate 9 uses illustrative Qiskit Aer depolarizing errors on transpiled sx/x/cx gates and symmetric ReadoutError on measure — NOT calibrations from real hardware.",
    ctaLabel: "Open Noise Lab",
    route: "noise-lab",
  },
  {
    id: "evidence",
    title: "8. What did our experiments actually show?",
    plain: "When we tested the frozen ML model fairly against random selection on 60 completely new graphs (8 real evaluations each), both beat short COBYLA optimization — but ML did NOT prove a reliable overall win over random selection.",
    analogy: "Good science reports the real scoreboard, including ties and surprising weaknesses.",
    technical: "Gate 6 paired results (n=60): ML − Random = +0.00020 (95% CI [−0.00918, +0.00948], Wilcoxon p = 0.5363). ML led on 5/6 families but lost on weighted cycles (−0.0334). Gate 9 showed 2.64% / 5.59% / 10.28% relative degradation across low / moderate / high illustrative noise.",
    ctaLabel: "Inspect Benchmark Lab",
    route: "benchmark-lab",
  },
];

export function DiscoverSciencePage() {
  const { setRoute } = useAppState();

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-5)" }}>
      <section className="panel">
        <h2 style={{ fontSize: "var(--text-xl)", fontWeight: 700 }}>Discover the Science</h2>
        <p style={{ color: "var(--text-secondary)", marginTop: 6, maxWidth: 720 }}>
          Plain-language explanations of every concept behind GraphPilot. Expand any card for the
          underlying math and honest experimental evidence.
        </p>
      </section>

      <div className="grid-2">
        {TOPICS.map((t) => (
          <section key={t.id} className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <h3 style={{ fontSize: "var(--text-lg)", fontWeight: 600 }}>{t.title}</h3>
            <p style={{ color: "var(--text-primary)", fontSize: "var(--text-sm)", lineHeight: 1.6 }}>
              {t.plain}
            </p>
            <p style={{ color: "var(--text-secondary)", fontSize: "var(--text-xs)", fontStyle: "italic" }}>
              Analogy: {t.analogy}
            </p>
            <details className="disclosure">
              <summary>Show technical detail</summary>
              <div className="disclosure-body" style={{ fontFamily: "var(--font-sans)", fontSize: "var(--text-sm)", lineHeight: 1.65 }}>
                {t.technical}
              </div>
            </details>
            <div style={{ marginTop: "auto" }}>
              <button className="btn btn-sm" onClick={() => setRoute(t.route)}>
                {t.ctaLabel} <ArrowRight size={13} />
              </button>
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
