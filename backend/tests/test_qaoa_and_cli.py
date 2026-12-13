"""Tests for QAOA p=1 circuit, mathematical reference, simulator, optimizer, and CLI."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from graphpilot.cli import main as cli_main
from graphpilot.graph import builtin_graph
from graphpilot.maxcut import evaluate_cut
from graphpilot.qaoa.circuit import build_qaoa_circuit, summarize_circuit
from graphpilot.qaoa.optimizer import optimize_qaoa
from graphpilot.qaoa.simulator import simulate_qaoa


def _independent_qaoa_p1_expected_cut(graph, gamma: float, beta: float) -> float:
    """Direct statevector simulation using explicit matrices (zero Qiskit circuit gates).

    Builds:
        |psi_0> = (1 / sqrt(2^n)) * [1, ..., 1]^T
        U_C(gamma) = diag(exp(-i * gamma * C(x)))
        U_B(beta) = (cos(beta) I - i sin(beta) X)^{otimes n}
    and returns <psi| C |psi>.
    """
    n = graph.n_nodes
    dim = 1 << n

    cuts = np.zeros(dim, dtype=float)
    for mask in range(dim):
        assignment = tuple((mask >> q) & 1 for q in range(n))
        cuts[mask] = evaluate_cut(graph, assignment).cut_value

    psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=complex)
    psi = np.exp(-1j * gamma * cuts) * psi

    rx_single = np.array(
        [
            [math.cos(beta), -1j * math.sin(beta)],
            [-1j * math.sin(beta), math.cos(beta)],
        ],
        dtype=complex,
    )
    mixer = np.array([[1.0]], dtype=complex)
    for _ in range(n):
        mixer = np.kron(rx_single, mixer)

    psi = mixer @ psi
    probs = np.abs(psi) ** 2
    return float(np.dot(probs, cuts))


def test_qaoa_circuit_structure_and_param_validation() -> None:
    g = builtin_graph("triangle")
    qc = build_qaoa_circuit(g, [0.4], [0.2], p=1, include_measurements=False)
    summary = summarize_circuit(qc, p=1)
    assert summary.n_qubits == 3
    assert summary.n_parameters == 2
    assert summary.depth > 0
    assert summary.gate_counts.get("h") == 3
    assert summary.gate_counts.get("rzz") == 3
    assert summary.gate_counts.get("rx") == 3

    with pytest.raises(ValueError, match="Expected 1 gamma and 1 beta"):
        build_qaoa_circuit(g, [0.1, 0.2], [0.3], p=1)
    with pytest.raises(ValueError, match="finite"):
        build_qaoa_circuit(g, [math.nan], [0.3], p=1)


@pytest.mark.parametrize("graph_name", ["path3", "triangle", "cycle4", "weighted_diamond", "empty2"])
def test_qaoa_matches_independent_mathematical_reference(graph_name: str) -> None:
    g = builtin_graph(graph_name)
    gamma = 0.73
    beta = 0.41

    ref_expected = _independent_qaoa_p1_expected_cut(g, gamma, beta)
    sim = simulate_qaoa(g, [gamma], [beta], p=1, mode="ideal")
    assert sim.mode == "ideal"
    assert sim.shots is None
    assert math.isfinite(sim.expected_cut)
    assert sim.expected_cut == pytest.approx(ref_expected, abs=1e-10)

    # Also double-check statevector normalization directly
    qc = build_qaoa_circuit(g, [gamma], [beta], p=1, include_measurements=False)
    sv = Statevector.from_instruction(qc)
    assert np.isclose(np.linalg.norm(sv.data), 1.0, atol=1e-12)


def test_sampled_mode_and_fixed_seed_reproducibility() -> None:
    g = builtin_graph("triangle")
    r1 = simulate_qaoa(g, [0.6], [0.4], p=1, mode="sampled", shots=1024, seed=42)
    r2 = simulate_qaoa(g, [0.6], [0.4], p=1, mode="sampled", shots=1024, seed=42)
    assert r1.mode == "sampled"
    assert r1.shots == 1024
    assert r1.counts is not None
    assert sum(r1.counts.values()) == 1024
    assert sum(r1.distribution.values()) == pytest.approx(1.0)
    assert math.isfinite(r1.expected_cut)
    assert r1.counts == r2.counts
    assert r1.expected_cut == pytest.approx(r2.expected_cut)


def test_optimizer_returns_metadata_and_is_reproducible_in_ideal_mode() -> None:
    g = builtin_graph("triangle")
    res1 = optimize_qaoa(g, p=1, mode="ideal", seed=42, maxiter=25, exact_optimum=2.0)
    res2 = optimize_qaoa(g, p=1, mode="ideal", seed=42, maxiter=25, exact_optimum=2.0)

    assert res1.n_evaluations == len(res1.trace) > 0
    assert res1.elapsed_seconds >= 0.0
    assert all(math.isfinite(v) for v in res1.final_gammas + res1.final_betas)
    assert res1.final_simulation.mode == "ideal"
    assert res1.approximation_ratio_expected is not None
    assert 0.0 <= res1.approximation_ratio_expected <= 1.0 + 1e-12
    assert res1.final_gammas == pytest.approx(res2.final_gammas)
    assert res1.final_betas == pytest.approx(res2.final_betas)
    assert res1.final_simulation.expected_cut == pytest.approx(res2.final_simulation.expected_cut)


def test_cli_demo_triangle_ideal_and_sampled(capsys: pytest.CaptureFixture[str]) -> None:
    code_ideal = cli_main(["demo", "--graph", "triangle", "--p", "1", "--mode", "ideal", "--seed", "42"])
    out_ideal = capsys.readouterr().out
    assert code_ideal == 0
    assert "Exact optimum cut: 2.0000" in out_ideal
    assert "Mode: ideal" in out_ideal
    assert "NOT a physical QPU" in out_ideal

    code_sampled = cli_main(
        ["demo", "--graph", "triangle", "--p", "1", "--mode", "sampled", "--shots", "512", "--seed", "42"]
    )
    out_sampled = capsys.readouterr().out
    assert code_sampled == 0
    assert "Mode: sampled | p=1 | shots=512 | seed=42" in out_sampled
