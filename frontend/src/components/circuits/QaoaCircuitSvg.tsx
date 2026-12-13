import type { CanonicalGraphResponse } from "../../api/schema";

interface QaoaCircuitSvgProps {
  graph: CanonicalGraphResponse;
  gamma?: number | null;
  beta?: number | null;
}

/**
 * Light frosted-white logical p=1 QAOA circuit schematic matching the verified convention:
 * H^{otimes n} -> RZZ(-gamma * w_uv) for each edge -> RX(2 * beta) on each qubit.
 */
export function QaoaCircuitSvg({ graph, gamma, beta }: QaoaCircuitSvgProps) {
  const n = graph.n_nodes;
  const maxEdgesShown = Math.min(graph.edges.length, 10);
  const shownEdges = graph.edges.slice(0, maxEdgesShown);

  const wireSpacing = 38;
  const topPad = 46;
  const leftPad = 70;
  const hX = leftPad + 30;
  const rzzStartX = hX + 68;
  const rzzStep = 46;
  const rxX = rzzStartX + Math.max(1, shownEdges.length) * rzzStep + 38;
  const width = rxX + 94;
  const height = topPad + Math.max(1, n) * wireSpacing + 30;

  const yForQubit = (q: number) => topPad + q * wireSpacing;

  return (
    <div style={{ width: "100%", overflowX: "auto" }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: "100%",
          minWidth: Math.min(width, 480),
          maxHeight: "440px",
          background: "linear-gradient(145deg, rgba(255,252,255,0.92), rgba(240,235,255,0.72) 55%, rgba(237,248,248,0.8))",
          border: "1px solid rgba(146, 113, 232, 0.22)",
          borderRadius: "var(--radius-md)",
          display: "block",
        }}
        role="img"
        aria-label={`Logical p=1 QAOA circuit schematic with ${n} qubits`}
      >
        {/* Layer labels */}
        <text x={hX} y={22} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#756b91" fontFamily="var(--font-mono)">
          Init (H)
        </text>
        <text
          x={rzzStartX + ((Math.max(1, shownEdges.length) - 1) * rzzStep) / 2}
          y={22}
          textAnchor="middle"
          fontSize={10.5}
          fontWeight={700}
          fill="#1b8f8b"
          fontFamily="var(--font-mono)"
        >
          Cost U_C: RZZ(−γ·w)
        </text>
        <text x={rxX} y={22} textAnchor="middle" fontSize={10.5} fontWeight={700} fill="#6b4ac4" fontFamily="var(--font-mono)">
          Mixer U_B: RX(2β)
        </text>

        {/* Wires & gates */}
        {graph.nodes.map((node, q) => {
          const y = yForQubit(q);
          return (
            <g key={`wire-${q}`}>
              <text
                x={leftPad - 10}
                y={y + 4}
                textAnchor="end"
                fontSize={11}
                fontWeight={600}
                fill="#44395f"
                fontFamily="var(--font-mono)"
              >
                q{q} ({String(node)})
              </text>
              <line x1={leftPad} y1={y} x2={width - 22} y2={y} stroke="#c8bfe0" strokeWidth={1.6} />
              {/* H gate (mint/pearl) */}
              <rect x={hX - 14} y={y - 12} width={28} height={24} rx={5} fill="#ffffff" stroke="#9271e8" strokeWidth={1.4} />
              <text x={hX} y={y + 4} textAnchor="middle" fontSize={11} fontWeight={700} fill="#44395f" fontFamily="var(--font-mono)">
                H
              </text>
              {/* RX gate (lavender/violet) */}
              <rect x={rxX - 28} y={y - 12} width={56} height={24} rx={5} fill="#f0ebff" stroke="#9271e8" strokeWidth={1.5} />
              <text x={rxX} y={y + 4} textAnchor="middle" fontSize={10} fontWeight={700} fill="#4f339c" fontFamily="var(--font-mono)">
                {beta !== null && beta !== undefined ? `RX(${(2 * beta).toFixed(2)})` : "RX(2β)"}
              </text>
            </g>
          );
        })}

        {/* RZZ cost edges (turquoise) */}
        {shownEdges.map((edge, idx) => {
          const x = rzzStartX + idx * rzzStep;
          const y1 = yForQubit(edge.u);
          const y2 = yForQubit(edge.v);
          const theta = gamma !== null && gamma !== undefined ? (-gamma * edge.weight).toFixed(2) : `-γ·${edge.weight.toFixed(1)}`;
          return (
            <g key={`rzz-${edge.u}-${edge.v}`}>
              <line x1={x} y1={y1} x2={x} y2={y2} stroke="#36cfc9" strokeWidth={2.2} />
              <circle cx={x} cy={y1} r={5} fill="#36cfc9" stroke="#fffcff" strokeWidth={1.4} />
              <circle cx={x} cy={y2} r={5} fill="#36cfc9" stroke="#fffcff" strokeWidth={1.4} />
              <text
                x={x}
                y={Math.max(y1, y2) + 16}
                textAnchor="middle"
                fontSize={8.5}
                fontWeight={600}
                fill="#1b7d79"
                fontFamily="var(--font-mono)"
              >
                {theta}
              </text>
            </g>
          );
        })}
      </svg>
      {graph.edges.length > maxEdgesShown && (
        <p style={{ marginTop: 6, fontSize: "0.75rem", color: "var(--text-secondary)" }}>
          Showing first {maxEdgesShown} of {graph.edges.length} logical RZZ edge interactions for readability.
        </p>
      )}
    </div>
  );
}
