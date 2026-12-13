"""Tests for graph validation, canonical bit-order, Max-Cut scoring, and exact brute force."""

from __future__ import annotations

import math

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from graphpilot.baselines.brute_force import MAX_BRUTE_FORCE_NODES, solve_maxcut_exact
from graphpilot.graph import build_graph, builtin_graph
from graphpilot.maxcut import (
    assignment_to_qiskit_bitstring,
    compute_approximation_ratio,
    evaluate_cut,
    evaluate_qiskit_bitstring,
    normalize_cut_score,
    qiskit_bitstring_to_assignment,
)


def test_path3_exact_optimum() -> None:
    g = builtin_graph("path3")
    sol = solve_maxcut_exact(g)
    assert sol.optimal_cut == pytest.approx(2.0)
    assert sol.total_weight == pytest.approx(2.0)
    assert sol.normalized_cut == pytest.approx(1.0)
    assert sol.num_optimal_assignments == 2
    assert sol.assignments_checked == 8


def test_triangle_exact_optimum() -> None:
    g = builtin_graph("triangle")
    sol = solve_maxcut_exact(g)
    assert sol.optimal_cut == pytest.approx(2.0)
    assert sol.total_weight == pytest.approx(3.0)
    assert sol.normalized_cut == pytest.approx(2.0 / 3.0)
    assert sol.num_optimal_assignments == 6


def test_cycle4_exact_optimum() -> None:
    g = builtin_graph("cycle4")
    sol = solve_maxcut_exact(g)
    assert sol.optimal_cut == pytest.approx(4.0)
    assert sol.total_weight == pytest.approx(4.0)
    assert sol.normalized_cut == pytest.approx(1.0)
    assert sol.num_optimal_assignments == 2


def test_weighted_diamond_manual_optimum() -> None:
    # Edges: (0,1,2), (1,2,3), (2,3,1), (0,3,4), (0,2,5); total = 15
    # Best cut: {0, 1} vs {2, 3} -> cuts (1,2)=3, (0,3)=4, (0,2)=5 -> 12
    # Wait: check {0} vs {1,2,3} -> cuts (0,1)=2, (0,3)=4, (0,2)=5 -> 11
    # Check {0, 3} vs {1, 2} -> cuts (0,1)=2, (2,3)=1, (0,2)=5 -> 8
    # Check {0, 1, 3} vs {2} -> cuts (1,2)=3, (2,3)=1, (0,2)=5 -> 9
    # Check {1, 3} vs {0, 2} -> cuts (0,1)=2, (1,2)=3, (2,3)=1, (0,3)=4 -> 10
    # So exact optimum = 12.0
    g = builtin_graph("weighted_diamond")
    sol = solve_maxcut_exact(g)
    assert sol.total_weight == pytest.approx(15.0)
    assert sol.optimal_cut == pytest.approx(12.0)
    assert sol.normalized_cut == pytest.approx(12.0 / 15.0)
    ev = evaluate_cut(g, [0, 0, 1, 1])
    assert ev.cut_value == pytest.approx(12.0)
    assert len(ev.cut_edges) == 3


def test_empty_graph_no_edges_handled_explicitly() -> None:
    g = builtin_graph("empty2")
    assert g.n_edges == 0
    assert g.total_weight == pytest.approx(0.0)
    ev = evaluate_cut(g, [0, 1])
    assert ev.cut_value == pytest.approx(0.0)
    assert ev.normalized_cut is None
    assert normalize_cut_score(0.0, 0.0) is None
    assert compute_approximation_ratio(0.0, 0.0) is None
    sol = solve_maxcut_exact(g)
    assert sol.optimal_cut == pytest.approx(0.0)
    assert sol.normalized_cut is None


def test_graph_validation_rejections() -> None:
    with pytest.raises(ValueError, match="at least one node"):
        build_graph([], [])
    with pytest.raises(ValueError, match="Duplicate node"):
        build_graph([0, 0], [])
    with pytest.raises(ValueError, match="Self-loop"):
        build_graph([0, 1], [(0, 0)])
    with pytest.raises(ValueError, match="Duplicate edge"):
        build_graph([0, 1], [(0, 1), (0, 1)])
    with pytest.raises(ValueError, match="Duplicate edge"):
        build_graph([0, 1], [(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="unknown|not in graph"):
        build_graph([0, 1], [(0, 2)])
    for bad_w in (0.0, -1.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="positive|finite"):
            build_graph([0, 1], [(0, 1, bad_w)])


def test_brute_force_node_limit_enforced() -> None:
    assert MAX_BRUTE_FORCE_NODES == 12
    g = build_graph(list(range(13)), [(0, 1)])
    with pytest.raises(ValueError, match="exceeding brute-force limit"):
        solve_maxcut_exact(g)


def test_canonical_bit_order_with_explicit_basis_state_circuit() -> None:
    # Apply X to qubit 0 ONLY in a 3-qubit circuit.
    # Qiskit statevector little-endian bitstring must be '001',
    # and our canonical assignment must have assignment[0] == 1, others 0.
    qc = QuantumCircuit(3)
    qc.x(0)
    probs = Statevector.from_instruction(qc).probabilities_dict()
    assert list(probs.keys()) == ["001"]
    assert probs["001"] == pytest.approx(1.0)

    assignment = qiskit_bitstring_to_assignment("001", 3)
    assert assignment == (1, 0, 0)
    assert assignment[0] == 1
    assert assignment_to_qiskit_bitstring(assignment) == "001"

    # Also test string node labels sorted deterministically: ('a', 'b', 'c') -> qubits (0, 1, 2)
    g = build_graph(["c", "a", "b"], [("a", "b", 2.0), ("b", "c", 3.0)], name="labeled")
    assert g.nodes == ("a", "b", "c")
    assert dict(g.node_to_qubit) == {"a": 0, "b": 1, "c": 2}
    ev = evaluate_qiskit_bitstring(g, "001")
    assert ev.assignment == (1, 0, 0)
    assert ev.partition_b == ("a",)
    assert ev.cut_value == pytest.approx(2.0)
