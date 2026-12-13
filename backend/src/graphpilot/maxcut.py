"""Pure classical Max-Cut scoring and canonical Qiskit bit-order conversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from graphpilot.graph import Edge, GraphSpec, NodeId


@dataclass(frozen=True)
class CutEvaluation:
    """Detailed Max-Cut evaluation for a single binary node assignment."""

    assignment: tuple[int, ...]
    cut_value: float
    total_weight: float
    normalized_cut: float | None
    partition_a: tuple[NodeId, ...]
    partition_b: tuple[NodeId, ...]
    cut_edges: tuple[Edge, ...]


def qiskit_bitstring_to_assignment(bitstring: str, n_nodes: int) -> tuple[int, ...]:
    """Convert a Qiskit little-endian measurement bitstring to a canonical node assignment.

    In Qiskit, measurement bitstrings are ordered ``c_{n-1} ... c_1 c_0`` where the
    rightmost character corresponds to qubit ``0``. This function returns a tuple
    ``assignment`` of length ``n_nodes`` where ``assignment[i]`` is the bit value
    measured on qubit ``i`` (which maps to ``graph.nodes[i]``).

    This is the single canonical bit-order conversion helper for the entire project.
    """
    cleaned = bitstring.strip().replace(" ", "")
    if len(cleaned) != n_nodes:
        raise ValueError(
            f"Bitstring length ({len(cleaned)}) does not match node count ({n_nodes}): {bitstring!r}"
        )
    if any(ch not in ("0", "1") for ch in cleaned):
        raise ValueError(f"Bitstring must contain only '0' and '1', got {bitstring!r}")
    return tuple(int(ch) for ch in reversed(cleaned))


def assignment_to_qiskit_bitstring(assignment: Sequence[int]) -> str:
    """Convert a canonical node assignment (index ``i`` -> qubit ``i``) to a Qiskit bitstring."""
    for bit in assignment:
        if bit not in (0, 1) or isinstance(bit, bool):
            raise ValueError(f"Assignment entries must be 0 or 1, got {bit!r}")
    return "".join(str(int(bit)) for bit in reversed(assignment))


def normalize_cut_score(cut_value: float, total_weight: float) -> float | None:
    """Return ``cut_value / total_weight``, or ``None`` if the graph has no edges."""
    if total_weight <= 0.0:
        return None
    return cut_value / total_weight


def compute_approximation_ratio(candidate_cut: float, exact_optimum: float | None) -> float | None:
    """Return ``candidate_cut / exact_optimum`` when an exact positive optimum is available."""
    if exact_optimum is None or exact_optimum <= 0.0:
        return None
    return candidate_cut / exact_optimum


def evaluate_cut(graph: GraphSpec, assignment: Sequence[int]) -> CutEvaluation:
    """Evaluate the classical Max-Cut objective for a canonical binary assignment.

    Objective:
        C(x) = sum_{(u,v) in E} w_{uv} * 1[x_u != x_v]
    """
    if len(assignment) != graph.n_nodes:
        raise ValueError(
            f"Assignment length ({len(assignment)}) does not match graph node count ({graph.n_nodes})."
        )
    canonical = tuple(int(b) for b in assignment)
    for b in assignment:
        if isinstance(b, bool) or b not in (0, 1):
            raise ValueError(f"Assignment entries must be 0 or 1, got {b!r}")

    cut_value = 0.0
    cut_edges: list[Edge] = []
    for edge in graph.edges:
        if canonical[edge.u] != canonical[edge.v]:
            cut_value += edge.weight
            cut_edges.append(edge)

    partition_a = tuple(graph.nodes[i] for i, b in enumerate(canonical) if b == 0)
    partition_b = tuple(graph.nodes[i] for i, b in enumerate(canonical) if b == 1)
    total_weight = graph.total_weight

    return CutEvaluation(
        assignment=canonical,
        cut_value=cut_value,
        total_weight=total_weight,
        normalized_cut=normalize_cut_score(cut_value, total_weight),
        partition_a=partition_a,
        partition_b=partition_b,
        cut_edges=tuple(cut_edges),
    )


def evaluate_qiskit_bitstring(graph: GraphSpec, bitstring: str) -> CutEvaluation:
    """Decode a Qiskit little-endian bitstring via the canonical helper and score it."""
    assignment = qiskit_bitstring_to_assignment(bitstring, graph.n_nodes)
    return evaluate_cut(graph, assignment)


def expected_cut_from_counts(graph: GraphSpec, counts: Mapping[str, int | float]) -> float:
    """Compute expected/mean cut value from Qiskit bitstring counts or probabilities."""
    total = float(sum(counts.values()))
    if total <= 0.0:
        raise ValueError("Counts/probabilities must have strictly positive total weight.")
    expected = 0.0
    for bitstring, weight in counts.items():
        if weight < 0:
            raise ValueError(f"Negative count/probability for {bitstring!r}: {weight}")
        evaluation = evaluate_qiskit_bitstring(graph, bitstring)
        expected += (float(weight) / total) * evaluation.cut_value
    return expected


def best_cut_from_counts(graph: GraphSpec, counts: Mapping[str, int | float]) -> tuple[str, CutEvaluation]:
    """Return the highest-cut observed Qiskit bitstring (ties broken by probability/count, then bitstring)."""
    if not counts:
        raise ValueError("Cannot select best bitstring from empty counts.")
    best_bitstring: str | None = None
    best_eval: CutEvaluation | None = None
    best_key: tuple[float, float, str] | None = None
    for bitstring, weight in counts.items():
        evaluation = evaluate_qiskit_bitstring(graph, bitstring)
        key = (evaluation.cut_value, float(weight), bitstring)
        if best_key is None or key > best_key:
            best_key = key
            best_bitstring = bitstring
            best_eval = evaluation
    assert best_bitstring is not None and best_eval is not None
    return best_bitstring, best_eval
