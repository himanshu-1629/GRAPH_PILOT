---
name: graphpilot-engineering
description: >-
  Engineering workflow, mathematical contract, ML evaluation discipline, and
  phase-gate rules for GraphPilot (ML-guided QAOA for Max-Cut). Use whenever
  planning, implementing, testing, benchmarking, debugging, or reviewing any
  part of GraphPilot.
---

# GraphPilot Engineering Skill

Before planning, editing, testing, benchmarking, or reviewing GraphPilot, read:
- `references/PROJECT_SPEC.md` — authoritative specification, Max-Cut/QAOA math, bit-order contract, ML design, and scientific claim rules.
- `references/PHASE_GATES.md` — explicit go/no-go gates (0–9) and required evidence.

## Workflow Rules

1. **Confirm scope & gate:** Check which phase gate is currently approved. Do not begin work belonging to a later gate.
2. **Audit before editing:** Inspect `pwd`, relevant files, `git status`, and active branch before making changes. Preserve existing user files and unrelated changes.
3. **Environment discipline:** Use a repo-local `.venv`. Never install into system Python, use `sudo`, or add unapproved dependencies (no Docker, databases, XGBoost, cloud hosting, or LLM APIs without approval).
4. **Verify APIs first:** Confirm installed Qiskit/Qiskit Aer versions and APIs before writing or pinning code. Prefer official documentation.

## Mathematical & Quantum Correctness

- Enforce the single documented Max-Cut objective and QAOA cost/mixer convention from `references/PROJECT_SPEC.md`.
- Maintain **one canonical conversion function** between Qiskit bitstrings and graph-node assignments; never scatter ad-hoc bit reversals.
- Keep classical Max-Cut scoring independent of Qiskit circuit construction.
- Always distinguish **ideal expectation mode** (statevector/probabilities) from **sampled mode** (Aer finite-shot counts with declared shots and seed).
- Reject self-loops, duplicate edges, and non-positive or non-finite edge weights at validation time.
- Label exact brute-force solvers as small-graph references with an enforced max-node limit.

## ML & Benchmarking Discipline (Gates 4–6)

- Store actual simulator evaluations append-only with versioned schema (JSONL or SQLite).
- Split train/validation/test strictly by **graph instance/group**, never by evaluation row.
- Keep ML-predicted scores strictly separate from observed simulator outcomes.
- Compare ML-guided candidate selection against baselines on **identical held-out graphs** with **equal simulator evaluation budgets**, paired seeds, and identical depth/mode/shot settings.
- Report mean, median, spread, and sample counts honestly—including negative or inconclusive outcomes.

## Stop / Go Behavior

- Execute real commands and tests for every meaningful change; report exact pass/fail counts and real CLI/test outputs.
- Never fabricate results, numbers, or claims.
- If a technical issue blocks progress (e.g., dependency incompatibility on macOS ARM64), stop and present the evidence plus safe alternatives.
- At the end of a milestone, report changed files, commands, test results, limitations, gate status, and the single next step—then **stop and wait for explicit approval**.
