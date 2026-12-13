# GraphPilot — Phase Gates

Each gate has strict go/no-go acceptance criteria. Do not start work belonging to a later gate until the current gate's evidence is demonstrated and the user approves advancing.

---

## Gate 0 — Workspace Audit, Support Files, and Plan Approval
- **Required evidence:**
  - Workspace path, file tree, Git branch, and `git status` inspected.
  - Host OS, CPU architecture, and Python installation facts verified.
  - Official Antigravity and Qiskit/Aer documentation checked (or gap stated honestly).
  - Persistent files created: `AGENTS.md`, `.agents/skills/graphpilot-engineering/{SKILL.md, references/PROJECT_SPEC.md, references/PHASE_GATES.md}`, `docs/IMPLEMENTATION_ROADMAP.md`, `docs/DECISIONS.md`, `README.md`.
  - Milestone 0/1 implementation plan presented and explicitly approved by the user.
- **Not yet allowed:** Installing dependencies, writing application source code, running experiments, or building API/UI.

## Gate 1 — Graph Model, Max-Cut Scorer, and Exact Tiny-Graph Solver
- **Required evidence:**
  - Repo-local `.venv` created; verified Qiskit/Aer/NumPy/SciPy/NetworkX/pytest versions installed and pinned.
  - Minimal 2-qubit CPU circuit smoke test executed and passing.
  - Graph validation rejects self-loops, duplicate edges (including reversed pairs), non-positive weights, and non-finite weights.
  - Deterministic node-to-qubit mapping and pure classical Max-Cut evaluator implemented.
  - Exact brute-force solver enforces a documented node-count limit.
  - Unit tests pass for P3 (opt=2), K3 (opt=2), C4 (opt=4), a manually verifiable weighted graph, and invalid-input rejection.
- **Not yet allowed:** ML surrogate, experiment ledger, FastAPI, React, noise models, or hardware integration.

## Gate 2 — QAOA p=1 Circuit and Real Local Simulator
- **Required evidence:**
  - Single canonical Qiskit bitstring-to-graph-assignment conversion function tested with explicit basis-state circuits.
  - QAOA `p=1` circuit implements Hadamard initialization, documented cost separator, and mixer with validated `gamma`/`beta`.
  - Tests verify qubit count, parameter count, and agreement between circuit probabilities/expectation and a direct mathematical/statevector reference on tiny graphs.
  - Ideal expectation mode and sampled Aer mode (declared `shots` and `seed`) return finite objective values and valid distributions clearly labeled by mode.
- **Not yet allowed:** ML surrogate, ledger, FastAPI, React, noise models.

## Gate 3 — Classical Optimizer and Reproducible CLI Demo
- **Required evidence:**
  - Classical parameter optimizer (e.g., SciPy COBYLA) wraps expected cut objective and records initial/final parameters, objective trace, evaluation count, elapsed time, mode, shots/seed, and output distribution.
  - Fixed-seed reproducibility verified to the extent supported by the simulator path.
  - Documented CLI demo (e.g., `python -m graphpilot.cli demo --graph triangle --p 1 --seed 42`) executes end-to-end and prints exact optimum (when computed), QAOA candidate partition, actual cut value, approximation ratio, mode, and reproducibility metadata without forcing optimality.
  - Full Milestone 1 pytest suite passes with reported exact pass/fail counts.
  - `README.md` and `docs/DECISIONS.md` updated with verified facts only.
- **Not yet allowed:** FastAPI, React, noise extension, cloud deployment.

## Gate 4 — Experiment Ledger and Reproducible Graph Generator
- **Required evidence:**
  - Append-only versioned experiment ledger (JSONL or SQLite) storing all required metadata fields per real simulator evaluation.
  - Reproducible multi-family graph generator with fixed seeds and descriptor extraction.
  - Tests verify schema validation, append-only behavior, and graph descriptor correctness.
- **Not yet allowed:** FastAPI, React, claiming ML improvement.

## Gate 5 — ML Surrogate Trained on Real Simulator Records
- **Required evidence:**
  - Constant/mean sanity baseline and scikit-learn regressor (`RandomForestRegressor` or `ExtraTreesRegressor`) trained strictly on real ledger records.
  - Strict graph-instance/group split separating train, validation, and test graphs (zero leakage across parameter rows of the same graph).
  - Test/validation metrics reported honestly with sample counts (number of graphs and rows).
  - Inference pipeline ranks a fixed candidate pool and keeps predicted scores separate from observed simulator outcomes.
- **Not yet allowed:** Displaying predicted scores as achieved quantum results, cherry-picking graphs.

## Gate 6 — Fair Equal-Budget Held-Out Benchmark
- **Required evidence:**
  - ML-guided selection compared against random/conventional baseline on identical held-out graph instances, paired seeds, equal simulator evaluation budgets, and matching depth/mode/shot settings.
  - Mean, median, spread, wall-clock time, prediction overhead, and exact approximation ratios (where computed) reported honestly—including negative or inconclusive outcomes.
- **Not yet allowed:** Overclaiming superiority without evidence.

## Gate 7 — FastAPI Backend
- **Required evidence:**
  - Typed Pydantic FastAPI layer wrapping the tested Python core without duplicating quantum logic.
  - Input limits, validation, explicit error responses, and automated API tests passing.
- **Not yet allowed:** Fabricated fallback responses or hardcoded benchmark outputs.

## Gate 8 — React + Vite Frontend
- **Required evidence:**
  - Scientific workbench consuming real FastAPI endpoints.
  - Explicit separation of ML predictions from simulator-observed results.
  - Loading, error, and empty states implemented; no fabricated success output on API failure.
  - Integration checks verified against the running backend.
- **Not yet allowed:** Presenting simulated results as physical QPU execution.

## Gate 9 — Optional Noise-Aware Extension
- **Required evidence:**
  - Controlled Qiskit Aer noise model run on the same graph instances as ideal mode.
  - Noise parameters, shots, seeds, and optimizer budgets recorded and exposed.
  - Degradation measured honestly; adaptive shot allocation (if attempted) compared against fixed-shot baseline under equal total shot budget.
