# GraphPilot — Gate 5 ML Surrogate Design & Results

## Part A: Pre-Implementation Data-Integrity Audit

### A1. Bitstring & Partition Consistency
Verified directly via a 6-qubit Qiskit basis-state circuit (`X` on qubits `0, 4, 5`) and `evaluate_qiskit_bitstring`:
- Qiskit little-endian bitstring (`c_5 c_4 c_3 c_2 c_1 c_0`) for qubits `(0, 4, 5)` set to `1` is **`"110001"`** (probability `1.0`).
- `qiskit_bitstring_to_assignment("110001", 6)` returns `(1, 0, 0, 0, 1, 1)`.
- Therefore `partition_a` (label `0`) = `(1, 2, 3)` and `partition_b` (label `1`) = `(0, 4, 5)`, with cut value `10.841341`.
- Assignment `(0, 1, 1, 1, 0, 0)` (bitstring `"001110"`) is the bitwise complement with swapped partitions and identical symmetric cut value `10.841341`.
- **Conclusion:** No defect exists in bitstring decoding, assignment conversion, partition construction, or serialization.

### A2. Explicit Approximation-Ratio Semantics (`schema_version = "1.1.0"`)
Added explicit fields to the optimizer-run ledger (`backend/src/graphpilot/data/ledger.py`) while preserving backward compatibility with historical `1.0.0` records:
- `expected_approximation_ratio = best_expected_objective / exact_optimum`
- `selected_solution_approximation_ratio = actual_cut_value / exact_optimum`
- Legacy `approximation_ratio` retained on `1.1.0` records (equal to `expected_approximation_ratio`). For `1.0.0` records, legacy `approximation_ratio` is interpreted as `expected_approximation_ratio`.

## Part B: Dataset & Parameter Sampling

- **Ledger:** `data/qaoa_parameter_evaluations.jsonl` (`schema_version = "1.0.0"`, `record_type = "qaoa_parameter_evaluation"`)
- **Manifest:** `data/dataset_manifest.json`
- **Graph suite:** 60 unique graphs (10 per family across `path`, `cycle`, `erdos_renyi`, `watts_strogatz`, `barabasi_albert`, `random_regular`), node sizes 4–12, 30 unweighted / 30 weighted.
- **Exclusions recorded:** 2 duplicate fingerprints (`watts_strogatz` seed `4000` and `random_regular` seed `6000` both collided with `7ad5e462d10fdd8943e043ef2f41c0c5b77c88fc001990a27bb4738cad419360`).
- **Parameter candidates:** 32 scrambled Sobol candidates (`seed = 42`) per graph over `gamma_scaled in [0, 2*pi]`, `beta in [0, pi]`, transformed via `gamma = gamma_scaled / mean_edge_weight`.
- **Total evaluations:** 1,920 real `ideal` statevector QAOA `p=1` evaluations.

## Part C: Features & Target

- **Target:** `simulated_normalized_expected_cut = expected_cut / total_weight`
- **Numeric features (17):** `n_nodes`, `n_edges`, `density`, `min_degree`, `max_degree`, `mean_degree`, `degree_variance`, `n_components`, `clustering_coefficient`, `min_weight`, `max_weight`, `mean_weight`, `std_weight`, `total_weight`, `gamma_scaled`, `beta`, `qaoa_p`
- **Categorical feature (1):** `graph_family` (OneHotEncoded inside scikit-learn `ColumnTransformer`)
- **Explicitly excluded (leakage protection):** `evaluation_id`, `graph_id`, `graph_seed`, `sampling_seed`, `canonical_graph`, `expected_cut`, `simulated_normalized_expected_cut`, `actual_cut_value`, `selected_bitstring`, `partition_a`, `partition_b`, `exact_optimum`, `approximation_ratio`, `expected_approximation_ratio`, `selected_solution_approximation_ratio`, `execution_duration_seconds`, `timestamp_utc`, `candidate_id`, `gamma`.

## Part D: Graph-Level Split & Evaluation Results

- **Split manifest:** `data/graph_splits.json` (`seed = 42`)
  - Train: 36 graphs (1,152 rows — 6 per family)
  - Validation: 12 graphs (384 rows — 2 per family)
  - Test: 12 graphs (384 rows — 2 per family)
  - Verified disjoint: `|train ∩ val| = 0`, `|train ∩ test| = 0`, `|val ∩ test| = 0`
- **Validation-selected model (lowest validation RMSE):** `extra_trees` (`RMSE = 0.0329`)

### Test Metrics (12 Held-Out Graphs, 384 Rows)

| Model | MAE | RMSE | R² | Spearman | Mean Per-Graph ρ | Top-1 Regret | Top-5 Regret | Hit@1 | Hit@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_mean` | 0.0719 | 0.0983 | -0.0061 | N/A | N/A | 0.0611 | 0.0198 | 0.00% | 8.33% |
| `random_forest` | 0.0247 | 0.0386 | 0.8448 | 0.8652 | 0.7709 | 0.0109 | 0.0009 | 66.67% | 83.33% |
| `extra_trees` (selected) | 0.0222 | 0.0369 | 0.8584 | 0.8611 | 0.7494 | 0.0121 | 0.0002 | 58.33% | 91.67% |

*Note:* High offline prediction accuracy on `p=1` ideal expectations does **not** by itself prove optimization speedup or quantum advantage; equal-budget online comparison is deferred to Gate 6.
