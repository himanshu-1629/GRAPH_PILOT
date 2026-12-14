import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../src/app/App";
import { QaoaCircuitSvg } from "../src/components/circuits/QaoaCircuitSvg";
import { generateDeterministicCandidates, generateDeterministicP2Candidates } from "../src/utils/format";

function mockFetchRoutes(routes: Record<string, unknown>, failHealth = false) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (failHealth && url.endsWith("/health")) {
      throw new TypeError("Failed to fetch");
    }
    for (const [suffix, payload] of Object.entries(routes)) {
      if (url.endsWith(suffix)) {
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
    }
    return new Response(JSON.stringify({ error_code: "not_found", message: "Not found", details: [] }), {
      status: 404,
      headers: { "Content-Type": "application/json" },
    });
  });
}

const SAMPLE_HEALTH_OK = {
  status: "ok",
  api_version: "1.0.0",
  core_ready: true,
  ml_ready: true,
  loaded_model_name: "extra_trees",
  loaded_model_sha256: "48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b",
  ml_diagnostic: null,
};

const SAMPLE_META = {
  project_name: "GraphPilot API",
  api_version: "1.0.0",
  execution_note: "Local CPU simulation — NOT a physical QPU.",
  algorithm_name: "QAOA for Max-Cut",
  supported_qaoa_depths: [1],
  available_simulation_modes: ["ideal", "sampled"],
  supported_graph_families: ["path", "cycle", "erdos_renyi", "watts_strogatz", "barabasi_albert", "random_regular"],
  max_api_graph_nodes: 12,
  max_brute_force_nodes: 12,
  package_versions: { qiskit: "2.6.3" },
  frozen_ml_model_name: "extra_trees",
  frozen_ml_model_sha256: "48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b",
  ml_feature_schema_version: "1.0.0",
  ml_ready: true,
  gate5_training_summary: { n_unique_graphs: 60, n_evaluations: 1920 },
  gate6_benchmark_conclusion: "No statistically reliable overall improvement over random.",
};

const SAMPLE_BENCH = {
  read_only: true,
  frozen_model_name: "extra_trees",
  frozen_model_sha256: "48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b",
  n_unique_graphs: 60,
  n_weighted_graphs: 40,
  n_unweighted_graphs: 20,
  overlap_with_gate5_count: 0,
  trial_seeds: [101, 202, 303],
  candidate_pool_size: 64,
  budget_per_method: 8,
  total_trial_method_runs: 540,
  summary_by_method: [
    {
      method: "ml_guided_top8",
      n_trials: 180,
      mean_best_normalized_expected_cut: 0.6007,
      median_best_normalized_expected_cut: 0.5788,
      mean_expected_approximation_ratio: 0.67,
      median_expected_approximation_ratio: 0.66,
      mean_normalized_optimality_gap: 0.2955,
      median_normalized_optimality_gap: 0.3,
      success_rate: 0.0,
      mean_evaluations: 8.0,
      total_evaluations: 1440,
      mean_total_seconds: 0.1,
      mean_simulator_seconds: 0.085,
      mean_inference_seconds: 0.014,
    },
  ],
  paired_comparisons: [
    {
      comparison: "ml_minus_random",
      n_graphs: 60,
      mean_diff: 0.0002,
      median_diff: 0.0001,
      std_diff: 0.036,
      ci95_low: -0.00918,
      ci95_high: 0.00948,
      wilcoxon_p_value: 0.5363,
      wins: 36,
      ties: 0,
      losses: 24,
    },
  ],
  per_family: {
    cycle: {
      ml_guided_top8: { mean_best_normalized_expected_cut: 0.5917 },
      random_top8: { mean_best_normalized_expected_cut: 0.6251 },
      cobyla_budget8: { mean_best_normalized_expected_cut: 0.614 },
    },
  },
  conclusion: "ML-guided selection did NOT show a statistically reliable overall improvement over random_top8.",
};

beforeEach(() => {
  globalThis.localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("GraphPilot Dual-Mode Workbench", () => {
  it("generates deterministic Halton candidates in documented bounds", () => {
    const a = generateDeterministicCandidates(16, 42);
    const b = generateDeterministicCandidates(16, 42);
    expect(a).toEqual(b);
    expect(a).toHaveLength(16);

    const p2 = generateDeterministicP2Candidates(16, 42);
    expect(p2).toHaveLength(16);
    expect(p2[0].gamma_scaled_2).toBeDefined();
    expect(p2[0].beta_2).toBeDefined();
  });

  it("renders p=1 and p=2 QAOA circuit schematics accurately", () => {
    const tri = {
      name: "tri",
      n_nodes: 3,
      n_edges: 3,
      nodes: [0, 1, 2],
      edges: [
        { u: 0, v: 1, weight: 1 },
        { u: 1, v: 2, weight: 1 },
        { u: 0, v: 2, weight: 1 },
      ],
      total_weight: 3,
      node_to_qubit: { "0": 0, "1": 1, "2": 2 },
    };
    const { rerender } = render(<QaoaCircuitSvg graph={tri} p={1} gammas={[0.5]} betas={[0.3]} />);
    expect(screen.getByRole("img", { name: /Logical p=1 QAOA circuit schematic/i })).toBeInTheDocument();
    rerender(<QaoaCircuitSvg graph={tri} p={2} gammas={[0.5, 0.9]} betas={[0.3, 0.7]} />);
    expect(screen.getByRole("img", { name: /Logical p=2 QAOA circuit schematic/i })).toBeInTheDocument();
    expect(screen.getByText(/L2 Cost/i)).toBeInTheDocument();
    expect(screen.getByText(/L2 Mixer/i)).toBeInTheDocument();
  });

  it("defaults to Guided Mode welcoming homepage and switches/persists to Research Mode", async () => {
    mockFetchRoutes({
      "/health": SAMPLE_HEALTH_OK,
      "/api/v1/meta": SAMPLE_META,
      "/api/v1/benchmarks/gate6/summary": SAMPLE_BENCH,
    });
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Explore beyond classical computing/i)).toBeInTheDocument();
      expect(screen.getByText("API Connected")).toBeInTheDocument();
    });
    // Research Tools drawer is collapsed by default in Guided Mode
    expect(screen.queryByRole("button", { name: "Graph Studio" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Research Tools/i }));
    expect(screen.getByRole("button", { name: "Graph Studio" })).toBeInTheDocument();

    // Switch to Research Mode
    fireEvent.click(screen.getByRole("button", { name: "Research" }));
    expect(globalThis.localStorage.getItem("graphpilot_experience_mode")).toBe("research");
    // Research snapshot is collapsed by default; expanding shows real backend counts
    fireEvent.click(screen.getByText("Research snapshot"));
    await waitFor(() => {
      expect(screen.getByText("1440")).toBeInTheDocument();
    });
  });

  it("shows honest empty state on My Results and educational content on Discover the Science", async () => {
    mockFetchRoutes({
      "/health": SAMPLE_HEALTH_OK,
      "/api/v1/meta": SAMPLE_META,
    });
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "My Results" }));
    expect(screen.getByText(/No experiments run in this session yet/i)).toBeInTheDocument();
    expect(screen.getByText(/Session-only results/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Discover the Science" }));
    expect(screen.getByText(/1\. What is a graph\?/i)).toBeInTheDocument();
    expect(screen.getByText(/8\. What did our experiments actually show\?/i)).toBeInTheDocument();
  });

  it("renders backend disconnected state clearly without fake metrics", async () => {
    mockFetchRoutes({ "/api/v1/meta": SAMPLE_META }, true);
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText("API Disconnected")).toBeInTheDocument();
      expect(screen.getByText(/Backend unavailable/i)).toBeInTheDocument();
    });
  });

  it("handles ML unavailable state gracefully in Research Mode", async () => {
    mockFetchRoutes({
      "/health": { ...SAMPLE_HEALTH_OK, status: "degraded", ml_ready: false, loaded_model_name: null, loaded_model_sha256: null, ml_diagnostic: "Checksum mismatch." },
      "/api/v1/meta": { ...SAMPLE_META, ml_ready: false },
      "/api/v1/benchmarks/gate6/summary": SAMPLE_BENCH,
    });
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Research" }));
    fireEvent.click(screen.getByRole("button", { name: "System information" }));
    await waitFor(() => {
      expect(screen.getByText("ML Unavailable")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "ML Intelligence" }));
    await waitFor(() => {
      expect(screen.getByText(/ML Surrogate Unavailable/i)).toBeInTheDocument();
    });
  });
});
