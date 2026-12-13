# GraphPilot — Experiment Ledger Schema & Reproducibility Workflow (Gate 4)

## Ledger Storage

- **Format:** Append-only JSONL (one complete, validated JSON object per line, UTF-8 encoded, `allow_nan=False`).
- **Interface:** `ExperimentLedger` abstract base class in `backend/src/graphpilot/data/ledger.py`, currently implemented by `JsonlExperimentLedger(path)`.
- **Schema version:** `1.0.0`.
- **Integrity rules:**
  - Every record is validated by `validate_record_dict()` before appending.
  - Duplicate `experiment_id` values are rejected.
  - Existing lines are never modified or overwritten (`open("a", encoding="utf-8")`).
  - Corrupt lines (blank lines, malformed JSON, invalid schema) raise `LedgerCorruptionError` with the exact 1-based line number and raw line.

## Canonical Graph Representation & Fingerprinting

Implemented in `backend/src/graphpilot/data/serialization.py`:
- `canonical_graph_dict(graph)` stores sorted `nodes` (defining qubit indices `0..n-1`) and sorted `edges` (`{"u": int, "v": int, "weight": float}` with `u < v`).
- `graph_fingerprint(graph)` computes the SHA-256 hex digest of the canonical compact JSON (`sort_keys=True`), independent of graph name or NetworkX construction order.
- `graph_from_canonical(data)` reconstructs and validates a `GraphSpec`.

## Supported Graph Families

Implemented in `backend/src/graphpilot/data/generator.py` (default node range `4..12`):
- `path` — path graph
- `cycle` — cycle graph (`n >= 3`)
- `erdos_renyi` — $G(n, p)$ with $p \in [0, 1]$ (may be disconnected / contain isolated nodes)
- `watts_strogatz` — small-world graph (even $k$, $2 \le k < n$, $p \in [0, 1]$)
- `barabasi_albert` — preferential attachment ($1 \le m < n$)
- `random_regular` — $d$-regular ($0 \le d < n$, $n \cdot d$ even)
- **Weighted variants:** `weighted=True` assigns positive weights in `[weight_low, weight_high]` deterministically via `numpy.random.default_rng(seed + 1_000_003)` over canonically sorted `(u, v)` edges.

## Structural Descriptor Definitions

Implemented in `backend/src/graphpilot/data/descriptors.py` (strictly separated from generator metadata):
- `n_nodes`, `n_edges`
- `density`: $2m / (n(n-1))$ (`0.0` for $n \le 1$)
- `min_degree`, `max_degree`, `mean_degree`, `degree_variance` (population variance, `ddof=0`)
- `n_components`: connected component count via NetworkX
- `clustering_coefficient`: unweighted NetworkX `average_clustering` (`0.0` for $n < 3$)
- `min_weight`, `max_weight`, `mean_weight`, `std_weight` (population std, `ddof=0`): `None` when `n_edges == 0`
- `total_weight`: `0.0` when `n_edges == 0`

## Experiment Record Fields (`schema_version = "1.0.0"`)

`schema_version`, `experiment_id`, `timestamp_utc`, `graph_id`, `canonical_graph`, `graph_family`, `graph_config`, `graph_seed`, `graph_descriptors`, `algorithm_name`, `algorithm_version`, `qaoa_p`, `circuit_config`, `initial_gammas`, `initial_betas`, `optimizer_name`, `optimizer_settings`, `evaluation_budget`, `simulator_mode`, `shots`, `simulator_seed`, `final_gammas`, `final_betas`, `best_expected_objective`, `selected_bitstring`, `partition_a`, `partition_b`, `actual_cut_value`, `exact_optimum`, `approximation_ratio`, `evaluation_count`, `execution_duration_seconds`, `environment_versions`, `status`, `diagnostics`.

## Leakage Prevention Readiness (for Future Gate 5–6)

Every record carries both `graph_id` (canonical SHA-256 fingerprint) and `graph_family`, enabling strict graph-level splits (`GroupShuffleSplit` / `GroupKFold` by `graph_id`) and optional held-out family evaluation without row leakage. No ML model is trained in Gate 4.
