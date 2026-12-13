"""Exact brute-force Max-Cut reference solver for small graphs only."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

from graphpilot.graph import GraphSpec
from graphpilot.maxcut import CutEvaluation, evaluate_cut


MAX_BRUTE_FORCE_NODES = 12


@dataclass(frozen=True)
class ExactSolution:
    """Exact Max-Cut reference output (never confused with a quantum simulation result)."""

    graph_name: str
    n_nodes: int
    n_edges: int
    optimal_cut: float
    total_weight: float
    normalized_cut: float | None
    optimal_assignment: tuple[int, ...]
    partition_a: tuple[int | str, ...]
    partition_b: tuple[int | str, ...]
    num_optimal_assignments: int
    assignments_checked: int
    elapsed_seconds: float


def solve_maxcut_exact(
    graph: GraphSpec,
    *,
    max_nodes: int = MAX_BRUTE_FORCE_NODES,
) -> ExactSolution:
    """Compute exact Max-Cut optimum by exhaustive search for small graphs.

    Enforces ``graph.n_nodes <= max_nodes`` (default ``12``, i.e. 4,096 assignments).
    This is strictly a small-graph validation reference, not a scalable competitor.
    """
    if graph.n_nodes > max_nodes:
        raise ValueError(
            f"Graph has {graph.n_nodes} nodes, exceeding brute-force limit max_nodes={max_nodes}."
        )

    start = time.perf_counter()
    best_eval: CutEvaluation | None = None
    best_count = 0
    total_assignments = 1 << graph.n_nodes

    for mask in range(total_assignments):
        assignment = tuple((mask >> qubit) & 1 for qubit in range(graph.n_nodes))
        ev = evaluate_cut(graph, assignment)
        if best_eval is None or ev.cut_value > best_eval.cut_value + 1e-12:
            best_eval = ev
            best_count = 1
        elif math.isclose(ev.cut_value, best_eval.cut_value, rel_tol=0.0, abs_tol=1e-12):
            best_count += 1

    elapsed = time.perf_counter() - start
    assert best_eval is not None

    return ExactSolution(
        graph_name=graph.name,
        n_nodes=graph.n_nodes,
        n_edges=graph.n_edges,
        optimal_cut=best_eval.cut_value,
        total_weight=best_eval.total_weight,
        normalized_cut=best_eval.normalized_cut,
        optimal_assignment=best_eval.assignment,
        partition_a=best_eval.partition_a,
        partition_b=best_eval.partition_b,
        num_optimal_assignments=best_count,
        assignments_checked=total_assignments,
        elapsed_seconds=elapsed,
    )
