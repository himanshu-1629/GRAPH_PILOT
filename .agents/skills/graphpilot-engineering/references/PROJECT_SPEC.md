# GraphPilot — Authoritative Project Specification

## 1. Project Identity

- **Name:** GraphPilot
- **Track:** 05 — Hybrid Quantum-Classical Computing
- **Working title:** ML-Guided, Noise-Aware Adaptive QAOA for Graph Optimization
- **Core algorithm:** Quantum Approximate Optimization Algorithm (QAOA)
- **Initial problem:** Max-Cut on small undirected weighted and unweighted graphs
- **Execution target:** Local Qiskit / Qiskit Aer CPU simulation
- **Primary differentiator:** A numerical ML surrogate trained on actual QAOA circuit evaluation records to predict and rank promising QAOA parameter candidates for previously unseen graphs, validated by real circuit simulation against fair, equal-budget baselines.

### Research Question

> Can an ML model trained on actual QAOA experiment records from other graph instances identify more promising QAOA parameter candidates for a previously unseen graph, using the same quantum-circuit evaluation budget as a conventional baseline?

This is a hypothesis to test, not a promised outcome. Negative or inconclusive results must be reported honestly with analysis of likely causes.

## 2. Three Technical Components

1. **Quantum circuit and simulator:** Construct actual Max-Cut QAOA circuits and evaluate them using Qiskit / Qiskit Aer on the local CPU.
2. **Classical optimization:** Optimize QAOA parameters using a transparent classical optimizer (e.g., SciPy COBYLA) while recording every objective evaluation and its result.
3. **Numerical ML-guided search:** Train a supervised model (`scikit-learn`) on real experiment records, rank candidate parameters on held-out graphs, and evaluate selected candidates on the quantum simulator.

The ML model proposes/ranks candidates only; it is **not** the source of truth. Final scores and bitstrings displayed as results must come from the quantum simulator or an explicitly labeled classical reference solver. Do not replace numerical ML with an LLM, chatbot, hand-written rules framed as learning, or fabricated data.

## 3. Mathematical & Quantum Contract

### Problem Definition

For a simple undirected graph $G=(V,E)$ with finite positive edge weights $w_{uv} > 0$, assign each vertex a binary label $x_u \in \{0,1\}$. The Max-Cut objective to **maximize** is:

$$C(x) = \sum_{(u,v)\in E} w_{uv} \cdot \mathbf{1}[x_u \neq x_v]$$

### QAOA Convention

Cost operator:

$$\hat{C} = \frac{1}{2} \sum_{(u,v)\in E} w_{uv} (I - Z_u Z_v)$$

Mixer operator:

$$\hat{B} = \sum_{u\in V} X_u$$

With depth $p$ and parameters $\gamma = (\gamma_1, \dots, \gamma_p)$, $\beta = (\beta_1, \dots, \beta_p)$:

- Initial state: $|+\rangle^{\otimes n} = H^{\otimes n}|0\rangle^{\otimes n}$
- Cost separator: $U_C(\gamma) = e^{-i \gamma \hat{C}} = \prod_{(u,v)\in E} e^{-i \gamma w_{uv} / 2} \cdot e^{+i (\gamma w_{uv} / 2) Z_u Z_v}$
  - In Qiskit, `RZZ(theta)` implements $e^{-i (\theta/2) Z \otimes Z}$.
  - Up to an irrelevant global phase $e^{-i \gamma w_{uv} / 2}$, implementing $e^{+i (\gamma w_{uv} / 2) Z_u Z_v}$ corresponds to `circuit.rzz(-gamma * w_uv, u, v)`.
  - Verify this sign convention explicitly in tests against a direct matrix/statevector reference!
- Mixer layer: $U_B(\beta) = e^{-i \beta \hat{B}} = \prod_{u\in V} e^{-i \beta X_u} = \prod_{u\in V} R_X(2\beta)$
  - In Qiskit, `RX(theta)` implements $e^{-i (\theta/2) X}$.
  - Therefore `circuit.rx(2.0 * beta, u)` implements $e^{-i \beta X_u}$.
- Standard initial parameter domains for documentation/sampling (subject to empirical scaling for weighted graphs):
  - $\gamma \in [0, 2\pi)$ (for unweighted graphs, $\gamma \in [0, \pi]$ often suffices by symmetry)
  - $\beta \in [0, \pi)$ (for unweighted graphs, $\beta \in [0, \pi/2]$ often suffices by symmetry)
- Global phase does not affect measurement probabilities or expectation values of observables, and is explicitly noted in code comments and tests.

### Constraints

- Start with QAOA depth `p = 1`; design interfaces so `p` can later be generalized, without tuning `p > 1` in Milestone 1.
- Simple undirected graphs only; finite positive weights (`w > 0`, not NaN/inf).
- Reject self-loops and duplicate edges (including reversed pairs `(u, v)` and `(v, u)`) at validation time.
- Deterministic node-to-qubit index mapping (`0..n-1` sorted canonically).
- Pure classical Max-Cut evaluator independent of Qiskit.
- Exact brute-force solver only for tiny graphs with an enforced maximum node limit (e.g., `MAX_BRUTE_FORCE_NODES = 12` or `14`, documented clearly). Never claim brute force as a scalable competitor.

### Canonical Bit-Order Mapping

Qiskit returns measurement bitstrings in little-endian order (`c_{n-1} ... c_1 c_0`, where the rightmost character corresponds to qubit `0`). Application graph assignments use index `0..n-1` matching sorted node IDs (`assignment[i]` = label for qubit/node `i`).

Create **one canonical conversion function** between Qiskit bitstrings and graph assignments, and test it with explicit basis-state circuits (e.g., applying `X` to qubit `0` only and verifying `assignment[0] == 1` and all others `0`). Do not scatter ad-hoc `[::-1]` reversals across the codebase.

### Simulation Modes

- **Ideal expectation mode:** exact statevector/probability distribution used to compute expected cut value $\langle \hat{C} \rangle$.
- **Sampled mode:** local Qiskit Aer finite-shot execution with declared `shots` and `seed`, returning measurement counts and sampled bitstrings.

Every result must explicitly state which mode produced it, along with `shots` and `seed` where applicable. No mocks or hardcoded candidate results in the execution path.

## 4. ML Surrogate & Experiment Ledger (Deferred Until Gates 4–6)

### Experiment Record Schema (Append-Only, Versioned)

Each record corresponds to one actual QAOA simulator evaluation on one graph and parameter vector:
- `schema_version`, `run_id`, `timestamp`
- `graph_id`, `graph_seed`, `graph_family`
- Graph descriptors: `n_nodes`, `n_edges`, `density`, degree statistics, connected components, clustering coefficient, edge-weight summary statistics
- `p`, `gammas`, `betas`
- `mode` (`ideal` or `sampled`), `shots`, `simulator_seed`
- Software versions (`qiskit`, `qiskit-aer`, `graphpilot`)
- `expected_cut` / `observed_cut`, `total_weight`, `normalized_cut`
- `exact_optimum`, `approximation_ratio` (only when actually computed by exact solver)
- `eval_index`, `elapsed_seconds`, `circuit_depth`, `gate_counts`

Store append-only using JSONL or SQLite (decision deferred to Gate 4). Never silently overwrite experiment history.

### Surrogate Model

- Baseline: constant/mean predictor.
- Initial models: scikit-learn `RandomForestRegressor` or `ExtraTreesRegressor`.
- Features: graph descriptors + candidate `gamma`/`beta` parameters.
- Target: normalized objective score from actual simulator evaluations.
- Inference flow on an unseen graph:
  1. Generate a fixed, reproducible candidate pool.
  2. Predict scores with the trained model.
  3. Rank and select top-$K$ candidates.
  4. Evaluate selected candidates on the quantum simulator.
  5. Optionally refine best evaluated candidate with the classical optimizer.
  6. Store ML predictions separately from observed simulator outcomes.

### Leakage Prevention & Fair Comparison

- Split by **graph instance/group**, never by individual evaluation row.
- Test graphs must be excluded from training, preprocessing decisions, and hyperparameter tuning.
- Report counts of train, validation, and test graph instances.
- Compare ML-guided vs. random/conventional baselines on identical held-out graphs, paired seeds, equal simulator evaluation budgets, and matching depth/mode/shot budget.
- Report mean, median, spread, wall-clock time, prediction overhead, and sample counts.

## 5. Later Application Layer (Deferred Until Gates 7–8)

- **FastAPI + Pydantic backend:** wraps tested core modules with no duplicated quantum logic. Planned endpoints: `/api/graphs/validate`, `/api/qaoa/run`, `/api/benchmarks/run`, `/api/models/status`, `/api/ml/rank-candidates`, `/api/experiments`.
- **React + Vite frontend:** scientific experiment workbench (graph workspace, run configuration, quantum results, ML intelligence, benchmark lab, experiment history). Real API data only, explicit loading/error/empty states, clear separation between ML predictions and simulator outcomes.

## 6. Optional Noise-Aware Extension (Deferred Until Gate 9)

- Controlled Qiskit Aer noise model on the same graph instances to measure degradation honestly.
- Record noise parameters, shots, seeds, and optimizer budgets.
- Adaptive shot allocation only as a stretch goal under equal total shot budget.
- Never describe simulated noise as physical quantum hardware execution.

## 7. Scientific Claim Restrictions

- Never describe local simulation as physical QPU execution.
- Never claim brute force is a fair scalability competitor.
- Never present ML-predicted scores as achieved quantum results.
- Never cherry-pick favorable graphs or seeds.
- Never claim features exist before they are implemented and verified.
