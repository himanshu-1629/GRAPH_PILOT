"""Gate 10 Part B tests: QAOA p=2 circuit structure, independent math reference, and simulation."""

from __future__ import annotations

import math
import numpy as np
import pytest

from graphpilot.graph import GraphSpec, build_graph
from graphpilot.maxcut import evaluate_cut
from graphpilot.qaoa.circuit import build_qaoa_circuit, summarize_circuit, validate_qaoa_parameters
from graphpilot.qaoa.optimizer import optimize_qaoa
from graphpilot.qaoa.simulator import simulate_qaoa


def _reference_p2_statevector_expected_cut(
    graph: GraphSpec,
    gammas: tuple[float, float],
    betas: tuple[float, float],
) -> float:
    """Independent direct NumPy statevector reference for p=2 QAOA Max-Cut."""
    n = graph.n_nodes
    dim = 1 << n
    state = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)

    # Precompute bitstrings and classical cut value C(x) in Qiskit little-endian basis:
    # index `idx` has qubit q bit = (idx >> q) & 1.
    cuts = np.zeros(dim, dtype=np.float64)
    for idx in range(dim):
        bits = tuple((idx >> q) & 1 for q in range(n))
        cuts[idx] = evaluate_cut(graph, bits).cut_value

    # Single-qubit X rotation RX(2 * beta) = cos(beta)*I - i*sin(beta)*X
    def apply_rx(vec: np.ndarray, qubit: int, beta: float) -> np.ndarray:
        c = math.cos(beta)
        s = -1j * math.sin(beta)
        out = np.empty_like(vec)
        mask = 1 << qubit
        for idx in range(dim):
            out[idx] = c * vec[idx] + s * vec[idx ^ mask]
        return out

    for layer in range(2):
        gamma = gammas[layer]
        beta = betas[layer]
        # Cost separator exp(-i * gamma * C_hat)
        state = state * np.exp(-1j * gamma * cuts)
        # Mixer layer prod_q RX(2 * beta)
        for q in range(n):
            state = apply_rx(state, q, beta)

    probs = np.abs(state) ** 2
    return float(np.dot(probs, cuts))


def _weighted_triangle() -> GraphSpec:
    return build_graph(
        nodes=[0, 1, 2],
        edges=[(0, 1, 1.5), (1, 2, 2.0), (0, 2, 0.75)],
        name="weighted_triangle",
    )


def test_p2_parameter_validation_and_ordering() -> None:
    g, b = validate_qaoa_parameters([0.4, 1.1], [0.2, 0.9], p=2)
    assert g == (0.4, 1.1)
    assert b == (0.2, 0.9)

    with pytest.raises(ValueError):
        validate_qaoa_parameters([0.4], [0.2, 0.9], p=2)
    with pytest.raises(ValueError):
        validate_qaoa_parameters([0.4, 1.1], [0.2], p=2)
    with pytest.raises(ValueError):
        validate_qaoa_parameters([0.4, float("nan")], [0.2, 0.9], p=2)


def test_p2_circuit_structure_and_layer_ordering() -> None:
    graph = _weighted_triangle()
    gammas = (0.35, 0.85)
    betas = (0.45, 0.25)

    qc = build_qaoa_circuit(graph, gammas, betas, p=2, include_measurements=False)
    summary = summarize_circuit(qc, p=2)

    assert summary.p == 2
    assert summary.n_qubits == 3
    assert summary.n_parameters == 4
    assert summary.gate_counts == {"h": 3, "rzz": 6, "rx": 6}
    assert summary.depth >= 5

    # Verify exact instruction sequence: H^3 -> (RZZ^3, RX^3) layer 1 -> (RZZ^3, RX^3) layer 2
    names = [inst.operation.name for inst in qc.data]
    assert names == ["h"] * 3 + ["rzz"] * 3 + ["rx"] * 3 + ["rzz"] * 3 + ["rx"] * 3

    # Verify exact parameter angles per layer
    params = [float(inst.operation.params[0]) if inst.operation.params else None for inst in qc.data]
    expected_l1_rzz = [-0.35 * 1.5, -0.35 * 0.75, -0.35 * 2.0]  # sorted edge order (0,1), (0,2), (1,2)
    expected_l2_rzz = [-0.85 * 1.5, -0.85 * 0.75, -0.85 * 2.0]
    assert params[3:6] == pytest.approx(expected_l1_rzz)
    assert params[6:9] == pytest.approx([2.0 * 0.45] * 3)
    assert params[9:12] == pytest.approx(expected_l2_rzz)
    assert params[12:15] == pytest.approx([2.0 * 0.25] * 3)


def test_p2_expectation_matches_independent_reference() -> None:
    graph = build_graph(
        nodes=[0, 1, 2, 3],
        edges=[(0, 1, 1.2), (1, 2, 0.8), (2, 3, 1.5), (0, 3, 2.1), (0, 2, 0.6)],
        name="weighted_4",
    )
    for gammas, betas in [((0.4, 1.1), (0.3, 0.7)), ((1.7, 0.5), (0.9, 0.2))]:
        sim = simulate_qaoa(graph, gammas, betas, p=2, mode="ideal")
        ref = _reference_p2_statevector_expected_cut(graph, gammas, betas)
        assert sim.p == 2
        assert sim.gammas == gammas
        assert sim.betas == betas
        assert sim.expected_cut == pytest.approx(ref, rel=1e-9, abs=1e-9)


def test_p2_sampled_reproducibility_and_cobyla() -> None:
    graph = _weighted_triangle()
    s1 = simulate_qaoa(graph, [0.5, 0.9], [0.3, 0.6], p=2, mode="sampled", shots=512, seed=17)
    s2 = simulate_qaoa(graph, [0.5, 0.9], [0.3, 0.6], p=2, mode="sampled", shots=512, seed=17)
    assert s1.shots == 512
    assert s1.counts == s2.counts
    assert s1.expected_cut == pytest.approx(s2.expected_cut)

    opt = optimize_qaoa(graph, p=2, mode="ideal", seed=11, maxiter=12)
    assert opt.p == 2
    assert len(opt.final_gammas) == 2
    assert len(opt.final_betas) == 2
    assert opt.n_evaluations >= 1
