import { useState } from "react";
import { ArrowRight, BarChart3, Brain, Cpu, Network } from "lucide-react";
import { useAppState, type PageRoute } from "../../app/providers";

interface JourneyStage {
  id: PageRoute;
  label: string;
  accent: string;
  hint: string;
  icon: typeof Network;
}

const STAGES: JourneyStage[] = [
  {
    id: "graph-studio",
    label: "Graph",
    accent: "#36cfc9",
    hint: "Model nodes and weighted edges as a Max-Cut optimization problem.",
    icon: Network,
  },
  {
    id: "quantum-lab",
    label: "Quantum Circuit",
    accent: "#9271e8",
    hint: "Run a local Qiskit/Aer p=1 QAOA circuit in ideal or sampled mode.",
    icon: Cpu,
  },
  {
    id: "ml-intelligence",
    label: "Machine Learning",
    accent: "#c4a7f7",
    hint: "Rank candidate parameters with the frozen Extra Trees surrogate.",
    icon: Brain,
  },
  {
    id: "benchmark-lab",
    label: "Results",
    accent: "#48bb91",
    hint: "Compare equal-budget outcomes honestly against random and COBYLA baselines.",
    icon: BarChart3,
  },
];

export function QuantumJourneyBar() {
  const { setRoute } = useAppState();
  const [activeId, setActiveId] = useState<PageRoute>("graph-studio");
  const active = STAGES.find((s) => s.id === activeId) ?? STAGES[0];

  return (
    <section className="v3-journey" aria-label="GraphPilot exploration journey">
      <div className="v3-journey-track">
        {STAGES.map((stage, idx) => {
          const Icon = stage.icon;
          const isActive = stage.id === activeId;
          return (
            <div key={stage.id} className="v3-journey-item">
              <button
                type="button"
                className={`v3-journey-pill ${isActive ? "active" : ""}`}
                onMouseEnter={() => setActiveId(stage.id)}
                onFocus={() => setActiveId(stage.id)}
                onClick={() => {
                  setActiveId(stage.id);
                  setRoute(stage.id);
                }}
                aria-label={`${stage.label}: ${stage.hint}`}
              >
                <span
                  className="v3-journey-icon"
                  style={{ color: stage.accent, borderColor: `${stage.accent}55` }}
                >
                  <Icon size={15} />
                </span>
                <span className="v3-journey-label">{stage.label}</span>
              </button>
              {idx < STAGES.length - 1 && (
                <ArrowRight size={14} className="v3-journey-arrow" aria-hidden="true" />
              )}
            </div>
          );
        })}
      </div>

      <p className="v3-journey-hint" role="status" aria-live="polite">
        <strong style={{ color: "var(--text-strong)" }}>{active.label}:</strong> {active.hint}
      </p>
    </section>
  );
}
