import { Sparkles } from "lucide-react";

interface QuantumConceptPanelProps {
  title: string;
  explanation: string;
  math?: string;
}

export function QuantumConceptPanel({ title, explanation, math }: QuantumConceptPanelProps) {
  const formulaLines = math
    ? math
        .split(" · ")
        .map((line) => line.trim())
        .filter(Boolean)
    : [];

  return (
    <aside className="concept-panel" aria-label={`Concept explanation: ${title}`}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 7,
          fontSize: "var(--text-xs)",
          fontWeight: 700,
          color: "var(--accent-violet)",
          textTransform: "uppercase",
          letterSpacing: "0.08em",
        }}
      >
        <Sparkles size={13} />
        <span>{title}</span>
      </div>
      <p
        style={{
          fontFamily: "var(--font-sans)",
          fontSize: "var(--text-sm)",
          fontWeight: 400,
          color: "var(--text-primary)",
          lineHeight: 1.65,
        }}
      >
        {explanation}
      </p>
      {formulaLines.length > 0 && (
        <details className="disclosure">
          <summary>Show mathematical definition</summary>
          <div className="disclosure-body">
            <div className="math-formula" role="math" aria-label={math}>
              {formulaLines.map((line, i) => (
                <span key={i} className="math-formula-line">
                  {line}
                </span>
              ))}
            </div>
          </div>
        </details>
      )}
    </aside>
  );
}
