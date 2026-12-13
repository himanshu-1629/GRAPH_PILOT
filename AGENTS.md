# AGENTS.md — GraphPilot Persistent Project Rules

These instructions apply to all agent work in the **GraphPilot** repository.

## Core Principles

1. **Core first, evidence second, UI third.** Build and verify the quantum/classical optimization core before the experiment ledger and ML surrogate, and verify the fair equal-budget benchmark before FastAPI or React.
2. **Plan and obtain approval before significant implementation.** Do not write application source code, install packages, or advance to a new milestone until the user explicitly approves it.
3. **Inspect and preserve existing user work.** Check `pwd`, file tree, Git status, and branch before edits. Never delete or overwrite existing user files, Git history, or uncommitted changes without approval.
4. **Work only on the explicitly approved milestone.** Do not silently expand scope or start future milestones (ML, API, UI, noise, deployment, hardware) ahead of their gate.
5. **Verify every meaningful change with real tests.** Run focused tests and the relevant suite. Report exact commands and actual pass/fail counts. Never claim a test passed without running it.

## Scientific & ML Integrity

6. **No fabricated science, outputs, or benchmark claims.** Never invent test results, simulator outputs, benchmark metrics, model performance, or references.
7. **Numerical ML is trained on real simulator-generated records.** Never replace the numerical ML contribution with an LLM, chatbot, hand-written rules framed as learning, or synthetic/mocked data.
8. **ML predictions never replace simulator evaluation.** Final scores and bitstrings shown as results must come from the quantum simulator or an explicitly labeled classical reference solver. Always separate predicted scores from observed simulator outcomes.
9. **Fair equal-budget baselines and graph-level data splits.** Split train/validation/test by graph instance/group (never by individual parameter evaluation rows). Compare ML-guided selection against conventional baselines on identical held-out graphs, paired seeds, and equal circuit-evaluation budgets. Honest negative or inconclusive results are valid and scientifically useful.
10. **Clearly distinguish local circuit simulation from a physical QPU.** Always state simulation mode (`ideal` expectation vs. `sampled` finite-shot counts), shot count, and seed.

## Engineering & Environment Safety

11. **Local environment and platform safety.** Use a repository-local virtual environment (`.venv`). Never install into system Python, use `sudo`, or modify global shell/system configuration without explicit approval. Prefer native Apple Silicon ARM64 packages on macOS; do not install CUDA/GPU-only packages.
12. **Check current official package APIs and versions.** Do not copy stale Qiskit/Aer pins or APIs from old tutorials. Verify compatibility and pin versions that actually install and pass smoke tests.
13. **Reproducible run metadata and secret hygiene.** Record seeds, software versions, parameters, and evaluation budgets. Never commit secrets, tokens, or API keys.
14. **Maintain `docs/DECISIONS.md`.** Record mathematical conventions, architectural decisions, compatibility findings, and unresolved questions.
15. **Avoid destructive git/shell operations.** Never run `git reset --hard`, `git clean`, mass formatters, or broad refactors without explicit user approval.

## Milestone Reporting Format

After every milestone or approved task group, report:
- Changed files
- Commands executed
- Actual test results (pass/fail counts)
- Known limitations or failures
- Current gate status (pass/blocked/in progress)
- One concrete next step (and wait for approval before advancing)

## Reusable Workspace Skill

Load and follow `.agents/skills/graphpilot-engineering/SKILL.md` whenever planning, implementing, testing, benchmarking, debugging, or reviewing GraphPilot.
