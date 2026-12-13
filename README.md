# GraphPilot (Quantum-Hackathon)

**Track 05 — Hybrid Quantum-Classical Computing**  
*ML-Guided, Noise-Aware Adaptive QAOA for Graph Optimization*

## Current Status

**Gate 9 complete — all GraphPilot gates (0–9) implemented and verified locally.**

- **Backend (Gates 0–7 + Gate 9 noise extension):** `pytest backend/tests` → `54 passed, 1 warning in 3.54s`
- **Frontend (Gate 8 + Gate 9 Noise Lab):** React 19.3 + Vite 8.4.2 + TypeScript → `typecheck` passed, `4 passed` Vitest tests, production build green in `188ms`.
- **Execution disclaimer:** All quantum and noise results are local CPU Qiskit/Qiskit Aer simulations using illustrative error profiles — **not** physical QPU execution.

### Local Startup (Two Terminals)

```bash
# Terminal 1 — FastAPI backend (127.0.0.1:8000)
source .venv/bin/activate
uvicorn graphpilot.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite workbench (127.0.0.1:5173)
cd frontend
npm install
npm run dev
```

No authentication, database, cloud deployment, noise model, or physical QPU execution is implemented yet.

## Verified Environment

- **OS / Architecture:** macOS 15.7.9 (`arm64`, Apple Silicon)
- **Python:** 3.13.5 (repo-local `.venv`)
- **Pinned Packages:** `qiskit==2.6.3`, `qiskit-aer==0.18.4`, `numpy==2.5.5`, `scipy==1.18.1`, `networkx==3.7`, `scikit-learn==1.10.0`, `joblib==1.6.0`, `pytest==9.2.0`
- **Execution Mode:** Local CPU simulation only (not physical QPU hardware)

## Quickstart (Verified Commands)

```bash
source .venv/bin/activate
pytest backend/tests
python -m graphpilot.cli demo --graph triangle --p 1 --mode ideal --seed 42
python -m graphpilot.cli demo --graph triangle --p 1 --mode sampled --shots 1024 --seed 42
```

## Implemented Scope (Gates 1–4)

- `backend/src/graphpilot/graph.py` — validated simple undirected weighted graph model and deterministic sorted node-to-qubit mapping (`0..n-1`)
- `backend/src/graphpilot/maxcut.py` — pure classical Max-Cut scorer, edge-less graph handling, and single canonical Qiskit little-endian bitstring conversion helper
- `backend/src/graphpilot/baselines/brute_force.py` — exact tiny-graph brute-force reference solver (`MAX_BRUTE_FORCE_NODES = 12`)
- `backend/src/graphpilot/qaoa/circuit.py` — QAOA `p=1` circuit (`H`, `RZZ(-gamma * w_uv)`, `RX(2 * beta)`) and structural summary
- `backend/src/graphpilot/qaoa/simulator.py` — explicitly separated `ideal` (exact statevector expectation) and `sampled` (Qiskit Aer finite-shot counts with declared `shots` and `seed`) modes
- `backend/src/graphpilot/qaoa/optimizer.py` — SciPy COBYLA optimizer recording trace, evaluation counts, parameters, and timing
- `backend/src/graphpilot/qaoa/results.py` — typed result dataclasses
- `backend/src/graphpilot/cli.py` — reproducible CLI demo
- `backend/src/graphpilot/data/` — canonical graph serialization & SHA-256 fingerprinting, deterministic 6-family graph generator (+ weighted variants), structural descriptor extraction, and versioned append-only JSONL experiment ledger (`docs/EXPERIMENT_SCHEMA.md`)
- `backend/tests/` — 32 passing pytest checks covering Gates 1–4

## Not Yet Implemented (Deferred Pending Approval)

- Numerical ML surrogate & graph-level splits (Gate 5)
- Fair equal-budget held-out benchmark (Gate 6)
- FastAPI backend (Gate 7) and React + Vite frontend (Gate 8)
- Controlled Aer noise models & adaptive shot allocation (Gate 9)
