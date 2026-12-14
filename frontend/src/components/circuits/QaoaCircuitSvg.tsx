import type { CanonicalGraphResponse } from "../../api/schema";

interface QaoaCircuitSvgProps {
  graph: CanonicalGraphResponse;
  p?: 1 | 2;
  gammas?: number[];
  betas?: number[];
  gamma?: number | null;
  beta?: number | null;
}

/**
 * Light frosted-white logical p=1 or p=2 QAOA circuit schematic matching the verified convention:
 * H^{otimes n} -> [RZZ(-gamma_l * w_uv) for each edge -> RX(2 * beta_l) on each qubit]_{l=1..p}.
 */
export function QaoaCircuitSvg({
  graph,
  p = 1,
  gammas,
  betas,
  gamma,
  beta,
}: QaoaCircuitSvgProps) {
  const n = graph.n_nodes;
  const depth = p === 2 ? 2 : 1;
  const gVec: Array<number | null> =
    gammas && gammas.length >= depth
      ? gammas.slice(0, depth)
      : depth === 2
        ? [gamma ?? null, null]
        : [gamma ?? null];
  const bVec: Array<number | null> =
    betas && betas.length >= depth
      ? betas.slice(0, depth)
      : depth === 2
        ? [beta ?? null, null]
        : [beta ?? null];

  const maxEdgesShown = Math.min(graph.edges.length, depth === 2 ? 6 : 10);
  const shownEdges = graph.edges.slice(0, maxEdgesShown);

  const wireSpacing = 38;
  const topPad = 46;
  const leftPad = 70;
  const hX = leftPad + 30;
  const rzzStep = depth === 2 ? 40 : 46;
  const layerSpan = Math.max(1, shownEdges.length) * rzzStep + 88;
  const layerStarts = Array.from({ length: depth }, (_, l) => hX + 64 + l * layerSpan);
  const rxXs = layerStarts.map((start) => start + Math.max(1, shownEdges.length) * rzzStep + 34);
  const width = rxXs[depth - 1] + 74;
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
          background:
            "linear-gradient(145deg, rgba(255,252,255,0.92), rgba(240,235,255,0.72) 55%, rgba(237,248,248,0.8))",
          border: "1px solid rgba(146, 113, 232, 0.22)",
          borderRadius: "var(--radius-md)",
          display: "block",
        }}
        role="img"
        aria-label={`Logical p=${depth} QAOA circuit schematic with ${n} qubits`}
      >
        <text x={hX} y={22} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#756b91" fontFamily="var(--font-mono)">
          Init (H)
        </text>
        {Array.from({ length: depth }, (_, l) => {
          const rzzMid = layerStarts[l] + ((Math.max(1, shownEdges.length) - 1) * rzzStep) / 2;
          return (
            <g key={`hdr-${l}`}>
              <text x={rzzMid} y={22} textAnchor="middle" fontSize={10} fontWeight={700} fill="#1b8f8b" fontFamily="var(--font-mono)">
                L{l + 1} Cost (γ{depth > 1 ? l + 1 : ""})
              </text>
              <text x={rxXs[l]} y={22} textAnchor="middle" fontSize={10} fontWeight={700} fill="#6b4ac4" fontFamily="var(--font-mono)">
                L{l + 1} Mixer (2β{depth > 1 ? l + 1 : ""})
              </text>
            </g>
          );
        })}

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
              <line x1={leftPad} y1={y} x2={width - 20} y2={y} stroke="#c8bfe0" strokeWidth={1.6} />
              <rect x={hX - 14} y={y - 12} width={28} height={24} rx={5} fill="#ffffff" stroke="#9271e8" strokeWidth={1.4} />
              <text x={hX} y={y + 4} textAnchor="middle" fontSize={11} fontWeight={700} fill="#44395f" fontFamily="var(--font-mono)">
                H
              </text>

              {Array.from({ length: depth }, (_, l) => {
                const bVal = bVec[l];
                return (
                  <g key={`rx-${l}-${q}`}>
                    <rect x={rxXs[l] - 28} y={y - 12} width={56} height={24} rx={5} fill="#f0ebff" stroke="#9271e8" strokeWidth={1.5} />
                    <text x={rxXs[l]} y={y + 4} textAnchor="middle" fontSize={9.5} fontWeight={700} fill="#4f339c" fontFamily="var(--font-mono)">
                      {bVal !== null && bVal !== undefined
                        ? `RX(${(2 * bVal).toFixed(2)})`
                        : depth > 1
                          ? `RX(2β${l + 1})`
                          : "RX(2β)"}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}

        {Array.from({ length: depth }, (_, l) => {
          const gVal = gVec[l];
          return shownEdges.map((edge, idx) => {
            const x = layerStarts[l] + idx * rzzStep;
            const y1 = yForQubit(edge.u);
            const y2 = yForQubit(edge.v);
            const theta =
              gVal !== null && gVal !== undefined
                ? (-gVal * edge.weight).toFixed(2)
                : depth > 1
                  ? `-γ${l + 1}·${edge.weight.toFixed(1)}`
                  : `-γ·${edge.weight.toFixed(1)}`;
            return (
              <g key={`rzz-${l}-${edge.u}-${edge.v}`}>
                <line x1={x} y1={y1} x2={x} y2={y2} stroke="#36cfc9" strokeWidth={2.2} />
                <circle cx={x} cy={y1} r={4.8} fill="#36cfc9" stroke="#fffcff" strokeWidth={1.4} />
                <circle cx={x} cy={y2} r={4.8} fill="#36cfc9" stroke="#fffcff" strokeWidth={1.4} />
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
          });
        })}
      </svg>
      {graph.edges.length > maxEdgesShown && (
        <p style={{ marginTop: 6, fontSize: "0.75rem", color: "var(--text-secondary)" }}>
          Showing first {maxEdgesShown} of {graph.edges.length} logical RZZ edge interactions per layer for readability.
        </p>
      )}
    </div>
  );
}
