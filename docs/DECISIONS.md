# GraphPilot — Architecture & Decision Log

Last updated: 2026-12-14 (Gate 9 complete — all planned MVP gates verified)

## Decided

### D-001 — Project Scope & Build Order
- **Decision:** Follow strict build order: Core first (Gates 1–3) → Evidence/ML (Gates 4–6) → API/UI (Gates 7–8) → Optional noise extension (Gate 9).
- **Rationale:** Ensures a scientifically defensible hybrid quantum-classical core and fair equal-budget ML benchmark before building UI layers.

### D-002 — First Coding Approval Scope
- **Decision:** The first coding session covers **Milestones 0 and 1 only** (environment setup, graph/Max-Cut/brute-force, QAOA `p=1`, local simulator, classical optimizer, CLI demo, tests). ML, ledger, FastAPI, React, noise, and hardware integrations are explicitly deferred.

### D-003 — Max-Cut Objective & QAOA Sign Convention
- **Decision:** Maximize $C(x) = \sum_{(u,v)\in E} w_{uv}\mathbf{1}[x_u \neq x_v]$ using:
  - Cost operator $\hat{C} = \frac{1}{2}\sum_{(u,v)\in E} w_{uv}(I - Z_u Z_v)$
  - Mixer operator $\hat{B} = \sum_{u\in V} X_u$
  - Cost separator $U_C(\gamma) = e^{-i\gamma \hat{C}}$ implemented with `rzz(-gamma * w_uv, u, v)` (ignoring global phase $e^{-i\gamma w_{uv}/2}$)
  - Mixer $U_B(\beta) = e^{-i\beta \hat{B}}$ implemented with `rx(2.0 * beta, u)`
  - Initial state $|+\rangle^{\otimes n}$ via Hadamard gates.
- **Rationale:** Consistent with standard Max-Cut QAOA literature and Qiskit's `RZZ(θ) = exp(-i θ/2 Z⊗Z)` / `RX(θ) = exp(-i θ/2 X)` definitions. Will be mathematically verified against direct statevector/matrix evaluation in tests.

### D-004 — Canonical Bit-Order Conversion
- **Decision:** Use a single canonical helper function converting Qiskit little-endian measurement bitstrings (`c_{n-1}...c_0`) to graph-node assignments indexed `0..n-1`.
- **Rationale:** Prevents silent bit-reversal bugs across scoring, sampling, and visualization.

### D-005 — Graph Validation Policy
- **Decision:** Simple undirected graphs only. Reject self-loops, duplicate edges (including reversed pairs `(u, v)` and `(v, u)`), non-positive weights (`w <= 0`), and non-finite weights (`NaN`, `inf`) at validation time.
- **Rationale:** Matches the Max-Cut mathematical contract cleanly and prevents silent input ambiguity.

### D-006 — Workspace-Level Agent Skill Location
- **Decision:** Place the reusable project skill at `.agents/skills/graphpilot-engineering/` with `SKILL.md` and `references/{PROJECT_SPEC.md, PHASE_GATES.md}`.
- **Rationale:** Verified against the local Antigravity `agy-customizations` guide: Antigravity automatically discovers `.agents/skills/*/SKILL.md` and root `AGENTS.md` in the workspace.

## Verified Local Environment & Dependency Pins (Verified 2026-12-14)

- **Host environment:** macOS 15.7.9 (`arm64`, Apple Silicon), Python 3.13.5 in repo-local `.venv`.
- **Verified pinned versions installed in `.venv` (native ARM64 wheels):**
  - `qiskit==2.6.3`
  - `qiskit-aer==0.18.4`
  - `numpy==2.5.5`
  - `scipy==1.18.1`
  - `networkx==3.7`
  - `pytest==9.2.0`
- **Smoke test verified:** 2-qubit Bell circuit via `Statevector.from_instruction` (`00`: 0.5, `11`: 0.5) and `AerSimulator(method="statevector")` (`shots=1024, seed_simulator=42` -> `{'00': 526, '11': 498}`).
- **Test suite verified:** `pytest backend/tests` -> `17 passed in 6.62s`.

### D-007 — Gate 4 JSONL Experiment Ledger & Canonical Graph Identity
- **Decision:** Use append-only JSONL behind an abstract `ExperimentLedger` interface, paired with SHA-256 canonical graph fingerprinting independent of NetworkX ordering and graph name.
- **Rationale:** Zero extra dependencies, human-readable line-delimited records, strict immutability and line-number corruption reporting, easy future migration to SQLite if scale demands it.

### D-008 — Gate 5 Schema v1.1.0, Separate Evaluation Ledger & ML Stack
- **Decision:**
  - Bump optimizer-run ledger to `schema_version = "1.1.0"` adding `expected_approximation_ratio` and `selected_solution_approximation_ratio` while keeping `1.0.0` backward-compatible.
  - Store individual parameter evaluations in a separate append-only ledger `data/qaoa_parameter_evaluations.jsonl` (`record_type = "qaoa_parameter_evaluation"`, `schema_version = "1.0.0"`).
  - Install and pin `scikit-learn==1.10.0` and `joblib==1.6.0` inside `.venv`.
  - Use strictly disjoint `graph_id`-grouped splits (`36` train / `12` val / `12` test graphs, 6/2/2 per family due to integer rounding on 10 graphs/family).
- **Verified results:** `36 passed in 2.20s` (Gates 1–5). Validation-selected `extra_trees` achieved test RMSE `0.0369`, R² `0.8584`, Hit@5 `91.67%` (vs. `dummy_mean` RMSE `0.0983`, R² `-0.0061`, Hit@5 `8.33%`). Full details in `docs/GATE5_ML_DESIGN.md`.

### D-009 — Gate 6 Fair Equal-Budget Benchmark Findings
- **Decision:** Freeze `data/ml_artifacts/models/extra_trees.joblib` (SHA-256 `48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b`) and evaluate on 60 fresh non-overlapping graphs (`0` overlap with Gate 5) × 3 paired seeds × 3 methods (`ml_guided_top8`, `random_top8`, `cobyla_budget8`) capped at `8` real ideal simulator evaluations (`4,320` total). Installed `matplotlib==3.11.2` in `.venv` for plots (`[benchmark]` extra).
- **Verified honest outcome:** Both `ml_guided_top8` (`+0.01343`, Wilcoxon `p=0.0208`) and `random_top8` (`+0.01323`, `p=0.0151`) beat 8-eval COBYLA. However, `ml_guided_top8` vs. `random_top8` showed **no statistically reliable overall gain** (`+0.00020`, 95% CI `[-0.00918, +0.00948]`, `p=0.5363`): ML beat Random on 5/6 families (`+0.0031` to `+0.0118`) but lost on weighted `cycle` graphs (`-0.0334`). Full report in `docs/GATE6_BENCHMARK_REPORT.md`. Tests: `40 passed in 2.61s`.

### D-010 — Gate 7 FastAPI Backend Architecture
- **Decision:** Add isolated typed FastAPI + Pydantic v2 integration layer under `backend/src/graphpilot/api/` (optional `[api]` extra: `fastapi==0.168.0`, `pydantic==2.14.4`, `uvicorn==0.56.0`, `httpx==0.29.0`). Reuse all existing GraphPilot modules strictly without duplicating quantum, graph, or ML logic.
- **Security & integrity:** Lifespan verifies frozen `extra_trees.joblib` SHA-256 (`48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b`) and `scikit-learn`/`joblib` versions before loading once; returns HTTP `503` on ML ranking if unavailable while keeping core routes operational. Binds to `127.0.0.1` with explicit dev CORS origins (`http://localhost:5173`, `http://127.0.0.1:5173`).
- **Verified tests:** `51 passed, 1 warning in 3.44s` (Gates 0–7). Live Uvicorn smoke checks passed on all endpoints including `/docs` (HTTP `200`).

### D-011 — Gate 8 React + Vite + TypeScript Scientific Workbench
- **Decision:** Build the frontend SPA under `frontend/` using `react==19.3.0`, `react-dom==19.3.0`, `vite==8.4.2`, `recharts==3.10.1`, `lucide-react`, TypeScript strict mode, and Vitest/React Testing Library. Custom CSS design tokens (graphite foundation, emerald/amber accents) and custom SVGs for graph canvas and logical `p=1` QAOA circuit schematic.
- **Scientific integrity:** Strictly consumes live Gate 7 FastAPI endpoints via `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`). Zero mocked quantum, ML, or benchmark outputs. Stale graph-specific results are automatically cleared when the selected graph changes.
- **Verified build & tests:** `npm run typecheck` (0 errors), `npm test` (`4 passed in 104ms`), `npm run build` (`built in 403ms`), Python regression `pytest backend/tests` (`51 passed, 1 warning in 3.64s`).

### D-012 — Gate 9 Controlled Qiskit Aer Noise Extension
- **Decision:** Add isolated `backend/src/graphpilot/noise/` using custom Qiskit Aer `NoiseModel(basis_gates=["rz", "sx", "x", "cx"])` with virtual/ideal `rz`, 1-qubit depolarizing on `sx`/`x`, 2-qubit depolarizing on `cx`, and symmetric `ReadoutError` on `measure`. Expose additive endpoints `GET /api/v1/noise/profiles` and `POST /api/v1/noise/compare` plus the frontend **Noise Lab** page without modifying `/api/v1/qaoa/optimize` or any Gate 0–8.5 artifacts.
- **Verified 18-graph experiment (3/family, sizes 4–8, 3 seeds, 2,048 shots, 162 controlled 5-condition comparisons):**
  - `ideal_sampled`: mean norm cut `0.6175`, rel. degradation `0.26%`, opt prob `17.17%`
  - `low` combined (`0.001 / 0.01 / 0.02`): `0.6020`, `2.64%` degradation, opt prob `15.60%`
  - `moderate` combined (`0.005 / 0.02 / 0.05`): `0.5828`, `5.59%` degradation, opt prob `13.89%`
  - `high` combined (`0.01 / 0.05 / 0.10`): `0.5522`, `10.28%` degradation, opt prob `11.36%`
- **Tests:** `pytest backend/tests` (`54 passed, 1 warning in 3.54s`), frontend `typecheck` (0 errors), `vitest` (`4 passed`), `vite build` (`188ms`).
- **Disclaimer:** All noise profiles are illustrative local simulation settings — NOT physical QPU calibrations or hardware execution.

## Resolved & Remaining Questions

- **Resolved (formerly Q-001):** JSONL chosen for Gate 4 experiment ledger (see `D-007` and `docs/EXPERIMENT_SCHEMA.md`).
- **Resolved (formerly Q-002):** `qiskit==2.6.3` and `qiskit-aer==0.18.4` are compatible and pass both the Bell-state smoke test and full test suite (`32 passed in 1.46s`) on Python 3.13.5 macOS ARM64.
- **Resolved (formerly Q-003):** `MAX_BRUTE_FORCE_NODES = 12` (approved and enforced in `baselines/brute_force.py`).
- **Resolved (formerly Q-004):** Repository layout `backend/pyproject.toml` + `backend/src/graphpilot/` with `python -m graphpilot.cli demo --graph triangle --p 1 --seed 42`.
- **Q-005 (Untracked starter prompt file):** `GraphPilot_All_in_One_Antigravity_Prompt.md` remains untouched and untracked in the repo root as requested.
