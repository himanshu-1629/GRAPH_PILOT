"""Local QAOA simulation in explicitly separated ``ideal`` and ``sampled`` modes."""

from __future__ import annotations

import time
from typing import Sequence

import qiskit
import qiskit_aer
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from graphpilot.graph import GraphSpec
from graphpilot.maxcut import best_cut_from_counts, expected_cut_from_counts
from graphpilot.qaoa.circuit import build_qaoa_circuit, summarize_circuit, validate_qaoa_parameters
from graphpilot.qaoa.results import SimulationMode, SimulationResult


def simulate_qaoa(
    graph: GraphSpec,
    gammas: Sequence[float],
    betas: Sequence[float],
    *,
    p: int = 1,
    mode: SimulationMode = "ideal",
    shots: int | None = None,
    seed: int | None = None,
) -> SimulationResult:
    """Evaluate a QAOA circuit on the local CPU simulator.

    Modes:
        - ``"ideal"``: Exact statevector probabilities and expected cut value.
          ``shots`` is ignored (recorded as ``None``).
        - ``"sampled"``: Local Qiskit Aer finite-shot simulation with declared
          ``shots`` (default 1024 if omitted) and optional ``seed``.
    """
    g_vals, b_vals = validate_qaoa_parameters(gammas, betas, p=p)
    if mode not in ("ideal", "sampled"):
        raise ValueError(f"Unknown simulation mode {mode!r}. Expected 'ideal' or 'sampled'.")

    start = time.perf_counter()

    if mode == "ideal":
        circuit = build_qaoa_circuit(graph, g_vals, b_vals, p=p, include_measurements=False)
        summary = summarize_circuit(circuit, p=p)
        statevector = Statevector.from_instruction(circuit)
        raw_probs = statevector.probabilities_dict()
        distribution = {str(k): float(v) for k, v in sorted(raw_probs.items()) if float(v) > 0.0}
        expected_cut = expected_cut_from_counts(graph, distribution)
        best_bitstring, best_eval = best_cut_from_counts(graph, distribution)
        counts: dict[str, int] | None = None
        recorded_shots: int | None = None
    else:
        effective_shots = 1024 if shots is None else int(shots)
        if effective_shots <= 0:
            raise ValueError(f"shots must be a positive integer in sampled mode, got {shots!r}.")
        circuit = build_qaoa_circuit(graph, g_vals, b_vals, p=p, include_measurements=True)
        summary = summarize_circuit(circuit, p=p)
        simulator = AerSimulator(method="statevector")
        transpiled = transpile(circuit, simulator, seed_transpiler=seed)
        run_kwargs: dict[str, object] = {"shots": effective_shots}
        if seed is not None:
            run_kwargs["seed_simulator"] = int(seed)
        job = simulator.run(transpiled, **run_kwargs)
        raw_counts = job.result().get_counts()
        counts = {str(k): int(v) for k, v in sorted(raw_counts.items())}
        total_counts = float(sum(counts.values()))
        distribution = {k: v / total_counts for k, v in counts.items()}
        expected_cut = expected_cut_from_counts(graph, counts)
        best_bitstring, best_eval = best_cut_from_counts(graph, counts)
        recorded_shots = effective_shots

    elapsed = time.perf_counter() - start
    total_weight = graph.total_weight
    normalized_expected = (expected_cut / total_weight) if total_weight > 0.0 else None

    return SimulationResult(
        mode=mode,
        p=p,
        gammas=g_vals,
        betas=b_vals,
        shots=recorded_shots,
        seed=seed,
        expected_cut=expected_cut,
        total_weight=total_weight,
        normalized_expected_cut=normalized_expected,
        distribution=distribution,
        counts=counts,
        best_bitstring=best_bitstring,
        best_cut_eval=best_eval,
        circuit_depth=summary.depth,
        gate_counts=summary.gate_counts,
        elapsed_seconds=elapsed,
        qiskit_version=str(qiskit.__version__),
        qiskit_aer_version=str(qiskit_aer.__version__),
    )
