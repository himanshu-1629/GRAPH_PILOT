# GraphPilot — Implementation Roadmap (24–48 Hour Hackathon Plan)

**Build Order:** Core first. Evidence second. UI third.

## Priority Tiers

- **Must-Have:** Gates 0–3 (working, tested QAOA core + CLI), Gate 4 (experiment ledger), Gate 5 (real-data ML surrogate with graph-level split), Gate 6 (fair equal-budget held-out benchmark).
- **Should-Have:** Gate 7 (FastAPI backend), Gate 8 (React + Vite workbench consuming live API).
- **Stretch:** Gate 9 (controlled Aer noise model comparison; adaptive shot allocation under equal total shot budget).

## Suggested Team Split (2–3 People)

- **Owner A — Quantum & Core:** graph model, Max-Cut scorer, brute-force reference, QAOA `p=1` circuit, Aer simulator, optimizer, CLI demo, noise stretch.
- **Owner B — Data, ML & Evaluation:** graph generator, append-only experiment ledger, descriptor extraction, scikit-learn surrogate, group splits, fair benchmark script & plots.
- **Owner C — API & Frontend (starts after Gate 3 contract freeze):** FastAPI/Pydantic wrappers, React + Vite workbench, integration verification, presentation assets.

## Timeline & Dependencies

| Window | Milestones / Gates | Key Deliverable | Stop / Go Condition |
| :--- | :--- | :--- | :--- |
| Hours 0–2 | Gate 0 (current) | Workspace audit, `AGENTS.md`, skill, roadmap, decisions, approved plan | User explicitly approves Milestone 0/1 plan |
| Hours 2–6 | Gates 1–3 | `.venv`, Qiskit/Aer smoke test, graph/Max-Cut/brute-force, canonical bit-order, QAOA `p=1`, COBYLA, CLI demo, pytest suite | All core tests pass + reproducible CLI demo runs |
| Hours 6–12 | Gate 4 | Multi-family graph generator + versioned append-only experiment ledger (JSONL/SQLite) | Real simulation records persisted & validated |
| Hours 12–18 | Gate 5 | Mean baseline + RandomForest/ExtraTrees surrogate with strict graph-group split | Zero graph leakage verified; predictions separated from observations |
| Hours 18–24 | Gate 6 | Held-out equal-budget benchmark (ML-guided vs. random/conventional) | Paired results with mean/median/spread honestly logged |
| Hours 24–34 | Gate 7 | FastAPI + Pydantic backend wrapping core modules | API tests pass against real core |
| Hours 34–44 | Gate 8 | React + Vite experiment workbench consuming real API | Live end-to-end flow verified; error/empty states tested |
| Hours 44–48 | Gate 9 (optional) & Polish | Aer noise comparison (if stable), README/docs finalization, demo rehearsal | Only verified claims in slides and README |

## Non-Negotiable Rule

Do not start a later gate until the previous gate's evidence exists and is approved. If time runs short, cut Gate 9 first, then trim UI polish — never cut Gates 1–6 or test verification.
