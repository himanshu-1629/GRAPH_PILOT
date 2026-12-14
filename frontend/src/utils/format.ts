import type { CanonicalGraphResponse, GraphInput, ParameterCandidateInput } from "../api/schema";

export function fmtNum(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  return value.toFixed(digits);
}

export function fmtPct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtMs(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "N/A";
  }
  return `${(seconds * 1000).toFixed(2)} ms`;
}

export function shortHash(hash: string | null | undefined, len = 12): string {
  if (!hash) return "N/A";
  return hash.length > len ? `${hash.slice(0, len)}…` : hash;
}

export function canonicalToGraphInput(graph: CanonicalGraphResponse): GraphInput {
  return {
    name: graph.name,
    nodes: [...graph.nodes],
    edges: graph.edges.map((e) => ({
      u: graph.nodes[e.u],
      v: graph.nodes[e.v],
      weight: e.weight,
    })),
  };
}

/** Deterministic Van der Corput radical inverse for low-discrepancy candidate generation. */
function radicalInverse(index: number, base: number): number {
  let result = 0;
  let f = 1 / base;
  let i = index;
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

/**
 * Generate deterministic low-discrepancy Halton(2, 3) candidates in
 * gamma_scaled ∈ [0, 2π], beta ∈ [0, π] offset by a deterministic seed.
 */
export function generateDeterministicCandidates(
  count: number,
  seed: number,
): ParameterCandidateInput[] {
  const safeCount = Math.max(1, Math.min(256, Math.floor(count)));
  const offset = Math.abs(Math.floor(seed)) % 997;
  const shiftG = ((offset * 0.61803398875) % 1);
  const shiftB = ((offset * 0.38196601125) % 1);
  const out: ParameterCandidateInput[] = [];
  for (let i = 0; i < safeCount; i++) {
    const u = (radicalInverse(i + 1, 2) + shiftG) % 1;
    const v = (radicalInverse(i + 1, 3) + shiftB) % 1;
    out.push({
      candidate_id: `halton_s${seed}_c${String(i).padStart(3, "0")}`,
      gamma_scaled: Number((u * 2 * Math.PI).toFixed(6)),
      beta: Number((v * Math.PI).toFixed(6)),
    });
  }
  return out;
}

/**
 * Generate deterministic 4D Halton(2, 3, 5, 7) candidates for p=2 QAOA in
 * gamma_scaled_l ∈ [0, 2π], beta_l ∈ [0, π].
 */
export function generateDeterministicP2Candidates(
  count: number,
  seed: number,
): ParameterCandidateInput[] {
  const safeCount = Math.max(1, Math.min(256, Math.floor(count)));
  const offset = Math.abs(Math.floor(seed)) % 997;
  const s1 = (offset * 0.61803398875) % 1;
  const s2 = (offset * 0.38196601125) % 1;
  const s3 = (offset * 0.75487766625) % 1;
  const s4 = (offset * 0.56984029099) % 1;
  const out: ParameterCandidateInput[] = [];
  for (let i = 0; i < safeCount; i++) {
    const u1 = (radicalInverse(i + 1, 2) + s1) % 1;
    const v1 = (radicalInverse(i + 1, 3) + s2) % 1;
    const u2 = (radicalInverse(i + 1, 5) + s3) % 1;
    const v2 = (radicalInverse(i + 1, 7) + s4) % 1;
    out.push({
      candidate_id: `halton4d_s${seed}_c${String(i).padStart(3, "0")}`,
      gamma_scaled: Number((u1 * 2 * Math.PI).toFixed(6)),
      beta: Number((v1 * Math.PI).toFixed(6)),
      gamma_scaled_2: Number((u2 * 2 * Math.PI).toFixed(6)),
      beta_2: Number((v2 * Math.PI).toFixed(6)),
    });
  }
  return out;
}

export function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
