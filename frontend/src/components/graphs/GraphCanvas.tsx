import type { CanonicalEdge, CanonicalGraphResponse, NodeId } from "../../api/schema";

interface GraphCanvasProps {
  graph: CanonicalGraphResponse;
  partitionA?: NodeId[] | null;
  partitionB?: NodeId[] | null;
  cutEdges?: CanonicalEdge[] | null;
  selectedNode?: NodeId | null;
  selectedEdge?: CanonicalEdge | null;
  onSelectNode?: (node: NodeId) => void;
  onSelectEdge?: (edge: CanonicalEdge) => void;
  height?: number;
}

export function GraphCanvas({
  graph,
  partitionA = null,
  partitionB = null,
  cutEdges = null,
  selectedNode = null,
  selectedEdge = null,
  onSelectNode,
  onSelectEdge,
  height = 340,
}: GraphCanvasProps) {
  const width = 560;
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.34;
  const n = graph.nodes.length;

  const coords = graph.nodes.map((_, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, n) - Math.PI / 2;
    return {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
    };
  });

  const setA = new Set((partitionA ?? []).map(String));
  const setB = new Set((partitionB ?? []).map(String));
  const hasPartition = setA.size > 0 || setB.size > 0;

  const cutKeySet = new Set(
    (cutEdges ?? []).map((e) => `${Math.min(e.u, e.v)}-${Math.max(e.u, e.v)}`),
  );

  const isEdgeCut = (e: CanonicalEdge) => {
    if (cutEdges) {
      return cutKeySet.has(`${Math.min(e.u, e.v)}-${Math.max(e.u, e.v)}`);
    }
    if (!hasPartition) return false;
    const nu = String(graph.nodes[e.u]);
    const nv = String(graph.nodes[e.v]);
    return (setA.has(nu) && setB.has(nv)) || (setB.has(nu) && setA.has(nv));
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: "100%",
          height: "auto",
          maxHeight: `${height}px`,
          background: "linear-gradient(145deg, rgba(255,252,255,0.88), rgba(237,248,248,0.82))",
          border: "1px solid rgba(146, 113, 232, 0.2)",
          borderRadius: "var(--radius-md)",
          display: "block",
        }}
        role="img"
        aria-label={`Graph visualization for ${graph.name} with ${graph.n_nodes} nodes and ${graph.n_edges} edges`}
      >
        <defs>
          <pattern id="gpPearlGrid" width="28" height="28" patternUnits="userSpaceOnUse">
            <path d="M 28 0 L 0 0 0 28" fill="none" stroke="rgba(146,113,232,0.08)" strokeWidth="0.8" />
          </pattern>
        </defs>
        <rect x="0" y="0" width={width} height={height} fill="url(#gpPearlGrid)" />

        {/* Edges */}
        {graph.edges.map((edge) => {
          const p1 = coords[edge.u];
          const p2 = coords[edge.v];
          const midX = (p1.x + p2.x) / 2;
          const midY = (p1.y + p2.y) / 2;
          const cut = isEdgeCut(edge);
          const isSelected =
            selectedEdge && selectedEdge.u === edge.u && selectedEdge.v === edge.v;
          const stroke = isSelected
            ? "#392d57"
            : cut
              ? "#36cfc9"
              : hasPartition
                ? "#c9c0df"
                : "#a99cd4";
          const strokeWidth = isSelected ? 3.5 : cut ? 2.8 : 1.8;
          return (
            <g
              key={`${edge.u}-${edge.v}`}
              style={{ cursor: onSelectEdge ? "pointer" : "default" }}
              onClick={() => onSelectEdge?.(edge)}
            >
              <line
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke={stroke}
                strokeWidth={strokeWidth}
                strokeDasharray={cut ? "6 3" : undefined}
              />
              {edge.weight !== 1.0 && (
                <g>
                  <rect
                    x={midX - 19}
                    y={midY - 9}
                    width={38}
                    height={18}
                    rx={5}
                    fill="#fffcff"
                    stroke={cut ? "#36cfc9" : "#d8cff0"}
                    strokeWidth={1}
                  />
                  <text
                    x={midX}
                    y={midY + 3.5}
                    textAnchor="middle"
                    fontSize={10}
                    fontWeight={600}
                    fontFamily="var(--font-mono)"
                    fill={cut ? "#17706d" : "#756b91"}
                  >
                    {edge.weight.toFixed(2)}
                  </text>
                </g>
              )}
            </g>
          );
        })}

        {/* Nodes */}
        {graph.nodes.map((node, i) => {
          const pt = coords[i];
          const key = String(node);
          const inA = setA.has(key);
          const inB = setB.has(key);
          const isSel = selectedNode !== null && String(selectedNode) === key;
          const fill = inA
            ? "#dcf7ee"
            : inB
              ? "#ffe6eb"
              : "#f0ebff";
          const stroke = isSel
            ? "#392d57"
            : inA
              ? "#48bb91"
              : inB
                ? "#e06c86"
                : "#9271e8";
          return (
            <g
              key={key}
              style={{ cursor: onSelectNode ? "pointer" : "default" }}
              onClick={() => onSelectNode?.(node)}
            >
              <circle
                cx={pt.x}
                cy={pt.y}
                r={19}
                fill={fill}
                stroke={stroke}
                strokeWidth={isSel ? 3 : 2}
              />
              <text
                x={pt.x}
                y={pt.y + 4}
                textAnchor="middle"
                fontSize={12}
                fontFamily="var(--font-mono)"
                fontWeight={700}
                fill="#392d57"
              >
                {key}
              </text>
            </g>
          );
        })}
      </svg>

      {hasPartition && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 14,
            fontSize: "0.75rem",
            color: "var(--text-secondary)",
            fontFamily: "var(--font-mono)",
          }}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ width: 10, height: 10, borderRadius: "50%", background: "#dcf7ee", border: "2px solid #48bb91", display: "inline-block" }} />
            Partition A (0)
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ width: 10, height: 10, borderRadius: "50%", background: "#ffe6eb", border: "2px solid #e06c86", display: "inline-block" }} />
            Partition B (1)
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ width: 18, height: 0, borderTop: "2.5px dashed #36cfc9", display: "inline-block" }} />
            Cut edge
          </span>
        </div>
      )}
    </div>
  );
}
