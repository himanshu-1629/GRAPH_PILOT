"""Controlled 5-condition noise comparison using identical graph and QAOA parameters."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import qiskit
import qiskit_aer
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from graphpilot.baselines.brute_force import MAX_BRUTE_FORCE_NODES, solve_maxcut_exact
from graphpilot.data.serialization import graph_fingerprint
from graphpilot.graph import GraphSpec
from graphpilot.maxcut import best_cut_from_counts, evaluate_qiskit_bitstring
from graphpilot.noise.models import (
    NOISE_BASIS_GATES,
    NoiseProfile,
    build_aer_noise_model,
)
from graphpilot.qaoa.circuit import build_qaoa_circuit


def _cut_stats_from_counts(
    graph: GraphSpec,
    counts: dict[str, int],
    *,
    exact_optimum: float | None,
    ideal_expected_cut: float,
) -> dict[str, Any]:
    total_shots = sum(counts.values())
    total_weight = float(graph.total_weight)
    cut_values: list[float] = []
    weights: list[float] = []
    opt_shots = 0

    cut_histogram: dict[str, int] = {}
    for bitstring, cnt in counts.items():
        ev = evaluate_qiskit_bitstring(graph, bitstring)
        cv = float(ev.cut_value)
        cut_values.append(cv)
        weights.append(float(cnt))
        key = f"{cv:.4f}"
        cut_histogram[key] = cut_histogram.get(key, 0) + int(cnt)
        if exact_optimum is not None and math.isclose(cv, exact_optimum, abs_tol=1e-6):
            opt_shots += int(cnt)

    probs = np.array(weights, dtype=float) / float(total_shots)
    cv_arr = np.array(cut_values, dtype=float)
    mean_cut = float(np.dot(probs, cv_arr))
    var_cut = float(np.dot(probs, (cv_arr - mean_cut) ** 2))
    stderr_cut = float(math.sqrt(var_cut / total_shots)) if total_shots > 0 else 0.0
    norm_cut = (mean_cut / total_weight) if total_weight > 0.0 else None
    approx_ratio = (mean_cut / exact_optimum) if (exact_optimum is not None and exact_optimum > 0.0) else None
    opt_prob = (opt_shots / float(total_shots)) if exact_optimum is not None else None

    diff_from_ideal = mean_cut - ideal_expected_cut
    rel_degradation = (
        (ideal_expected_cut - mean_cut) / ideal_expected_cut
        if ideal_expected_cut > 0.0
        else None
    )

    best_bs, best_ev = best_cut_from_counts(graph, counts)
    norm_counts = {
        str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }
    dist = {k: v / float(total_shots) for k, v in norm_counts.items()}

    return {
        "estimated_expected_cut": mean_cut,
        "estimated_cut_stderr": stderr_cut,
        "estimated_normalized_cut": norm_cut,
        "selected_bitstring": str(best_bs),
        "selected_cut_value": float(best_ev.cut_value),
        "approximation_ratio": approx_ratio,
        "optimal_measurement_probability": opt_prob,
        "diff_from_ideal_expectation": float(diff_from_ideal),
        "relative_degradation": None if rel_degradation is None else float(rel_degradation),
        "shots": int(total_shots),
        "counts": norm_counts,
        "top_distribution": dict(list(dist.items())[:16]),
        "cut_value_histogram": dict(sorted(cut_histogram.items(), key=lambda kv: float(kv[0]))),
    }


def _run_aer_condition(
    graph: GraphSpec,
    tqc,
    *,
    noise_model,
    shots: int,
    seed: int,
    exact_optimum: float | None,
    ideal_expected_cut: float,
    condition_name: str,
    simulator_mode: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # AerSimulator automatic method selects density_matrix / statevector trajectories safely
    sim = AerSimulator(method="automatic", noise_model=noise_model)
    job = sim.run(tqc, shots=int(shots), seed_simulator=int(seed))
    raw_counts = job.result().get_counts()
    elapsed = time.perf_counter() - t0
    counts = {str(k): int(v) for k, v in raw_counts.items()}
    stats = _cut_stats_from_counts(
        graph,
        counts,
        exact_optimum=exact_optimum,
        ideal_expected_cut=ideal_expected_cut,
    )
    applied_instructions = sorted(str(x) for x in noise_model.noise_instructions) if noise_model is not None else []
    executed_ops = {str(k): int(v) for k, v in tqc.count_ops().items()}
    matched_noisy_ops = [op for op in applied_instructions if op in executed_ops]

    return {
        "condition": condition_name,
        "simulator_mode": simulator_mode,
        "is_hardware_result": False,
        "noise_instructions_configured": applied_instructions,
        "noise_instructions_matched_in_circuit": matched_noisy_ops,
        "execution_duration_seconds": float(elapsed),
        **stats,
    }


def run_noise_comparison(
    graph: GraphSpec,
    gamma: float,
    beta: float,
    profile: NoiseProfile,
    *,
    p: int = 1,
    shots: int = 2048,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 5 controlled conditions on identical ``(graph, gamma, beta, p=1)``."""
    if p != 1:
        raise ValueError(f"Gate 9 supports p=1 only, got p={p}.")
    if graph.n_edges == 0:
        raise ValueError("Noise comparison requires a graph with at least one edge.")
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")
    profile.validate()

    exact_sol = solve_maxcut_exact(graph) if graph.n_nodes <= MAX_BRUTE_FORCE_NODES else None
    exact_opt = None if exact_sol is None else float(exact_sol.optimal_cut)

    # 1. Ideal statevector expectation (deterministic)
    t0 = time.perf_counter()
    qc_ideal = build_qaoa_circuit(graph, [gamma], [beta], p=1, include_measurements=False)
    sv = Statevector.from_instruction(qc_ideal)
    ideal_probs = {str(k): float(v) for k, v in sv.probabilities_dict().items() if float(v) > 0.0}
    ideal_exp = 0.0
    ideal_opt_prob = 0.0 if exact_opt is not None else None
    for bs, prob in ideal_probs.items():
        cv = float(evaluate_qiskit_bitstring(graph, bs).cut_value)
        ideal_exp += prob * cv
        if exact_opt is not None and math.isclose(cv, exact_opt, abs_tol=1e-6):
            ideal_opt_prob = (ideal_opt_prob or 0.0) + prob
    ideal_elapsed = time.perf_counter() - t0

    ideal_condition = {
        "condition": "ideal_statevector",
        "simulator_mode": "ideal",
        "is_hardware_result": False,
        "expected_cut": float(ideal_exp),
        "normalized_expected_cut": float(ideal_exp / graph.total_weight),
        "approximation_ratio": (ideal_exp / exact_opt) if (exact_opt and exact_opt > 0) else None,
        "optimal_measurement_probability": ideal_opt_prob,
        "top_distribution": dict(sorted(ideal_probs.items(), key=lambda kv: (-kv[1], kv[0]))[:16]),
        "execution_duration_seconds": float(ideal_elapsed),
    }

    # Transpile measured circuit ONCE against the explicit basis-gate set
    qc_meas = build_qaoa_circuit(graph, [gamma], [beta], p=1, include_measurements=True)
    tqc = transpile(qc_meas, basis_gates=list(NOISE_BASIS_GATES), seed_transpiler=int(seed))
    transpiled_ops = {str(k): int(v) for k, v in tqc.count_ops().items()}

    # 2. Ideal finite-shot simulation (noiseless Aer)
    ideal_sampled = _run_aer_condition(
        graph,
        tqc,
        noise_model=None,
        shots=shots,
        seed=seed,
        exact_optimum=exact_opt,
        ideal_expected_cut=ideal_exp,
        condition_name="ideal_sampled",
        simulator_mode="sampled",
    )

    # 3. Gate noise only (no readout noise)
    nm_gate = build_aer_noise_model(profile, include_gate_noise=True, include_readout_noise=False)
    gate_noisy = _run_aer_condition(
        graph,
        tqc,
        noise_model=nm_gate,
        shots=shots,
        seed=seed,
        exact_optimum=exact_opt,
        ideal_expected_cut=ideal_exp,
        condition_name="gate_noise_only",
        simulator_mode="noisy_sampled",
    )

    # 4. Readout noise only (no gate noise)
    nm_readout = build_aer_noise_model(profile, include_gate_noise=False, include_readout_noise=True)
    readout_noisy = _run_aer_condition(
        graph,
        tqc,
        noise_model=nm_readout,
        shots=shots,
        seed=seed,
        exact_optimum=exact_opt,
        ideal_expected_cut=ideal_exp,
        condition_name="readout_noise_only",
        simulator_mode="noisy_sampled",
    )

    # 5. Combined gate + readout noise
    nm_combined = build_aer_noise_model(profile, include_gate_noise=True, include_readout_noise=True)
    combined_noisy = _run_aer_condition(
        graph,
        tqc,
        noise_model=nm_combined,
        shots=shots,
        seed=seed,
        exact_optimum=exact_opt,
        ideal_expected_cut=ideal_exp,
        condition_name="combined_noise",
        simulator_mode="noisy_sampled",
    )

    return {
        "is_hardware_result": False,
        "noise_parameters_are_illustrative": True,
        "simulator_mode": "noisy_sampled",
        "graph_id": graph_fingerprint(graph),
        "graph_name": graph.name,
        "n_nodes": int(graph.n_nodes),
        "n_edges": int(graph.n_edges),
        "total_weight": float(graph.total_weight),
        "p": 1,
        "gamma": float(gamma),
        "beta": float(beta),
        "shots": int(shots),
        "seed": int(seed),
        "noise_profile": profile.to_dict(),
        "transpilation": {
            "basis_gates": list(NOISE_BASIS_GATES),
            "depth": int(tqc.depth()),
            "gate_counts": transpiled_ops,
        },
        "exact_optimum_reference": exact_opt,
        "conditions": {
            "ideal_statevector": ideal_condition,
            "ideal_sampled": ideal_sampled,
            "gate_noise_only": gate_noisy,
            "readout_noise_only": readout_noisy,
            "combined_noise": combined_noisy,
        },
        "environment_versions": {
            "qiskit": str(qiskit.__version__),
            "qiskit_aer": str(qiskit_aer.__version__),
        },
    }
