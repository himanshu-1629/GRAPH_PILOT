// Strict TypeScript types matching the verified FastAPI OpenAPI 3.1.0 schemas.

export type SimulationMode = "ideal" | "sampled";

export type GraphFamily =
  | "path"
  | "cycle"
  | "erdos_renyi"
  | "watts_strogatz"
  | "barabasi_albert"
  | "random_regular";

export type NodeId = number | string;

export interface ApiErrorDetail {
  field: string | null;
  message: string;
}

export interface ApiErrorResponse {
  error_code: string;
  message: string;
  details: ApiErrorDetail[];
}

export interface ApiHealthResponse {
  status: "ok" | "degraded";
  api_version: string;
  core_ready: boolean;
  ml_ready: boolean;
  loaded_model_name: string | null;
  loaded_model_sha256: string | null;
  ml_diagnostic: string | null;
  ml_p2_ready?: boolean;
  loaded_p2_model_name?: string | null;
  loaded_p2_model_sha256?: string | null;
  ml_p2_diagnostic?: string | null;
}

export interface Gate5TrainingSummary {
  n_unique_graphs?: number;
  n_evaluations?: number;
  family_counts?: Record<string, number>;
  simulator?: { mode?: string; qaoa_p?: number };
}

export interface ApiMetadataResponse {
  project_name: string;
  api_version: string;
  execution_note: string;
  algorithm_name: string;
  supported_qaoa_depths: number[];
  available_simulation_modes: SimulationMode[];
  supported_graph_families: GraphFamily[];
  max_api_graph_nodes: number;
  max_brute_force_nodes: number;
  package_versions: Record<string, string>;
  frozen_ml_model_name: string | null;
  frozen_ml_model_sha256: string | null;
  ml_feature_schema_version: string;
  ml_ready: boolean;
  frozen_p2_ml_model_name?: string | null;
  frozen_p2_ml_model_sha256?: string | null;
  ml_p2_ready?: boolean;
  gate5_training_summary: Gate5TrainingSummary | null;
  gate6_benchmark_conclusion: string;
}

export interface EdgeInput {
  u: NodeId;
  v: NodeId;
  weight?: number;
}

export interface GraphInput {
  nodes: NodeId[];
  edges: EdgeInput[];
  name?: string;
}

export interface CanonicalEdge {
  u: number;
  v: number;
  weight: number;
}

export interface CanonicalGraphResponse {
  name: string;
  nodes: NodeId[];
  edges: CanonicalEdge[];
  node_to_qubit: Record<string, number>;
  n_nodes: number;
  n_edges: number;
  total_weight: number;
}

export interface GraphDescriptorsResponse {
  n_nodes: number;
  n_edges: number;
  density: number;
  min_degree: number;
  max_degree: number;
  mean_degree: number;
  degree_variance: number;
  n_components: number;
  clustering_coefficient: number;
  min_weight: number | null;
  max_weight: number | null;
  mean_weight: number | null;
  std_weight: number | null;
  total_weight: number;
}

export interface GraphGenerateRequest {
  family: GraphFamily;
  n_nodes: number;
  seed: number;
  p?: number | null;
  k?: number | null;
  m?: number | null;
  d?: number | null;
  weighted: boolean;
  weight_low?: number;
  weight_high?: number;
}

export interface GraphRecordResponse {
  graph_id: string;
  family: string | null;
  seed: number | null;
  generation_config: Record<string, unknown> | null;
  graph: CanonicalGraphResponse;
  descriptors: GraphDescriptorsResponse;
}

export interface GraphTemplateListResponse {
  templates: GraphRecordResponse[];
}

export interface GraphValidateResponse {
  valid: boolean;
  graph_id: string | null;
  graph: CanonicalGraphResponse | null;
  descriptors: GraphDescriptorsResponse | null;
  errors: string[];
}

export interface ExactMaxCutResponse {
  result_type: string;
  graph_id: string;
  optimal_cut: number;
  total_weight: number;
  normalized_cut: number | null;
  optimal_assignment: number[];
  partition_a: NodeId[];
  partition_b: NodeId[];
  cut_edges: CanonicalEdge[];
  num_optimal_assignments: number;
  assignments_checked: number;
  elapsed_seconds: number;
}

export interface QaoaOptimizeRequest {
  graph: GraphInput;
  p: 1 | 2;
  mode: SimulationMode;
  shots?: number | null;
  seed: number;
  maxiter: number;
}

export interface QaoaOptimizeResponse {
  result_type: string;
  graph_id: string;
  p: number;
  mode: SimulationMode;
  shots: number | null;
  seed: number | null;
  optimizer_name: string;
  maxiter: number;
  evaluation_count: number;
  optimizer_success: boolean;
  optimizer_message: string;
  initial_gammas: number[];
  initial_betas: number[];
  final_gammas: number[];
  final_betas: number[];
  best_expected_cut: number;
  total_weight: number;
  normalized_expected_cut: number;
  selected_bitstring: string;
  decoded_assignment: number[];
  partition_a: NodeId[];
  partition_b: NodeId[];
  actual_selected_cut_value: number;
  exact_optimum_reference: number | null;
  expected_approximation_ratio: number | null;
  selected_solution_approximation_ratio: number | null;
  circuit_depth: number;
  gate_counts: Record<string, number>;
  top_distribution: Record<string, number>;
  execution_duration_seconds: number;
}

export interface ParameterCandidateInput {
  candidate_id?: string | null;
  gamma_scaled: number;
  beta: number;
  gamma_scaled_2?: number | null;
  beta_2?: number | null;
}

export interface RankCandidatesRequest {
  graph: GraphInput;
  graph_family: GraphFamily;
  p: 1 | 2;
  candidates: ParameterCandidateInput[];
}

export interface RankedCandidateItem {
  rank: number;
  candidate_index: number;
  candidate_id: string;
  gamma_scaled: number;
  gamma: number;
  beta: number;
  gamma_scaled_2?: number | null;
  gamma_2?: number | null;
  beta_2?: number | null;
  predicted_normalized_expected_cut: number;
  is_prediction: true;
  simulator_evaluated: false;
}

export interface RankCandidatesResponse {
  is_prediction: true;
  simulator_evaluated: false;
  disclaimer: string;
  qaoa_p?: number;
  model_name: string;
  model_sha256: string;
  graph_id: string;
  graph_family: GraphFamily;
  n_candidates: number;
  inference_duration_seconds: number;
  ranked_candidates: RankedCandidateItem[];
}

export interface BenchmarkMethodSummary {
  method: string;
  n_trials: number;
  mean_best_normalized_expected_cut: number;
  median_best_normalized_expected_cut: number;
  mean_expected_approximation_ratio: number;
  median_expected_approximation_ratio: number;
  mean_normalized_optimality_gap: number;
  median_normalized_optimality_gap: number;
  success_rate: number;
  mean_evaluations: number;
  total_evaluations: number;
  mean_total_seconds: number;
  mean_simulator_seconds: number;
  mean_inference_seconds: number;
}

export interface PairedComparisonSummary {
  comparison: string;
  n_graphs: number;
  mean_diff: number;
  median_diff: number;
  std_diff: number;
  ci95_low: number;
  ci95_high: number;
  wilcoxon_p_value: number | null;
  wins: number;
  ties: number;
  losses: number;
}

export interface Gate6BenchmarkSummaryResponse {
  read_only: boolean;
  frozen_model_name: string;
  frozen_model_sha256: string;
  n_unique_graphs: number;
  n_weighted_graphs: number;
  n_unweighted_graphs: number;
  overlap_with_gate5_count: number;
  trial_seeds: number[];
  candidate_pool_size: number;
  budget_per_method: number;
  total_trial_method_runs: number;
  summary_by_method: BenchmarkMethodSummary[];
  paired_comparisons: PairedComparisonSummary[];
  per_family: Record<string, Record<string, Record<string, number>>>;
  conclusion: string;
}

export type NoiseProfileName = "low" | "moderate" | "high";

export interface NoiseProfileResponse {
  name: string;
  description: string;
  p_1q_depolarizing: number;
  p_2q_depolarizing: number;
  p_readout_bit_flip: number;
  is_illustrative: boolean;
  basis_gates: string[];
  noisy_1q_gates: string[];
  noisy_2q_gates: string[];
  virtual_ideal_gates: string[];
  readout_error_convention: string;
}

export interface NoiseProfilesListResponse {
  is_hardware_result: false;
  noise_parameters_are_illustrative: true;
  profiles: NoiseProfileResponse[];
}

export interface NoiseCompareRequest {
  graph: GraphInput;
  p: 1;
  gamma: number;
  beta: number;
  profile: NoiseProfileName;
  shots: number;
  seed: number;
}

export interface NoiseConditionResult {
  condition: string;
  simulator_mode: string;
  is_hardware_result: boolean;
  expected_cut?: number;
  normalized_expected_cut?: number;
  estimated_expected_cut?: number;
  estimated_cut_stderr?: number;
  estimated_normalized_cut?: number | null;
  selected_bitstring?: string;
  selected_cut_value?: number;
  approximation_ratio: number | null;
  optimal_measurement_probability: number | null;
  diff_from_ideal_expectation?: number;
  relative_degradation?: number | null;
  shots?: number;
  top_distribution: Record<string, number>;
  execution_duration_seconds: number;
  noise_instructions_matched_in_circuit?: string[];
}

export interface NoiseCompareResponse {
  is_hardware_result: false;
  noise_parameters_are_illustrative: true;
  simulator_mode: "noisy_sampled";
  graph_id: string;
  graph_name: string;
  n_nodes: number;
  n_edges: number;
  total_weight: number;
  p: number;
  gamma: number;
  beta: number;
  shots: number;
  seed: number;
  noise_profile: Record<string, unknown>;
  transpilation: {
    basis_gates: string[];
    depth: number;
    gate_counts: Record<string, number>;
  };
  exact_optimum_reference: number | null;
  conditions: Record<string, NoiseConditionResult>;
  environment_versions: Record<string, string>;
}
