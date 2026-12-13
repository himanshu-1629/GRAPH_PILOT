"""Command-line demonstration for GraphPilot Milestone 1."""

from __future__ import annotations

import argparse
import sys

from graphpilot import __version__
from graphpilot.baselines.brute_force import MAX_BRUTE_FORCE_NODES, solve_maxcut_exact
from graphpilot.graph import builtin_graph
from graphpilot.qaoa.optimizer import optimize_qaoa


def _fmt_ratio(value: float | None) -> str:
    return "N/A (no edges or no exact optimum)" if value is None else f"{value:.6f}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m graphpilot.cli",
        description="GraphPilot Milestone 1 — Local QAOA for Max-Cut CLI demo",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run a reproducible QAOA Max-Cut demo on a tiny built-in graph.")
    demo.add_argument(
        "--graph",
        default="triangle",
        choices=["path3", "triangle", "cycle4", "weighted_diamond", "empty2"],
        help="Built-in graph name (default: triangle).",
    )
    demo.add_argument("--p", type=int, default=1, help="QAOA depth (default: 1).")
    demo.add_argument(
        "--mode",
        default="ideal",
        choices=["ideal", "sampled"],
        help="Simulation mode: 'ideal' exact statevector or 'sampled' Aer shots (default: ideal).",
    )
    demo.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Shot count for sampled mode (ignored in ideal mode; default: 1024).",
    )
    demo.add_argument("--seed", type=int, default=42, help="Random/simulator seed (default: 42).")
    demo.add_argument(
        "--maxiter",
        type=int,
        default=40,
        help="COBYLA max iterations (default: 40).",
    )
    return parser


def _run_demo(args: argparse.Namespace) -> int:
    graph = builtin_graph(args.graph)
    shots = None if args.mode == "ideal" else args.shots

    exact = None
    if graph.n_nodes <= MAX_BRUTE_FORCE_NODES:
        exact = solve_maxcut_exact(graph)

    opt = optimize_qaoa(
        graph,
        p=args.p,
        mode=args.mode,
        shots=shots,
        seed=args.seed,
        maxiter=args.maxiter,
        exact_optimum=None if exact is None else exact.optimal_cut,
    )
    sim = opt.final_simulation
    best_ev = sim.best_cut_eval

    print("=== GraphPilot Milestone 1 Demo (Local Simulation — NOT a physical QPU) ===")
    print(f"Graph: {graph.name} | nodes={graph.n_nodes} | edges={graph.n_edges} | total_weight={graph.total_weight:.4f}")
    print(f"Canonical node->qubit mapping: {dict(graph.node_to_qubit)}")
    print(f"Software: graphpilot={__version__} | qiskit={sim.qiskit_version} | qiskit-aer={sim.qiskit_aer_version}")
    print()

    print("--- Classical Reference Solver (Exact Brute Force — NOT a QAOA result) ---")
    if exact is not None:
        print(f"Exact optimum cut: {exact.optimal_cut:.4f} (normalized: {_fmt_ratio(exact.normalized_cut)})")
        print(f"Example optimal assignment: {exact.optimal_assignment} | A={exact.partition_a} | B={exact.partition_b}")
        print(f"Optimal assignments count: {exact.num_optimal_assignments}/{exact.assignments_checked} | elapsed={exact.elapsed_seconds:.6f}s")
    else:
        print(f"Skipped (graph exceeds MAX_BRUTE_FORCE_NODES={MAX_BRUTE_FORCE_NODES}).")
    print()

    print("--- QAOA Optimization Result (Local Simulator) ---")
    print(f"Mode: {sim.mode} | p={opt.p} | shots={sim.shots} | seed={opt.seed}")
    print(f"Optimizer: {opt.optimizer_name} | maxiter={opt.maxiter} | evaluations={opt.n_evaluations} | success={opt.success}")
    print(f"Initial gammas={[round(v, 6) for v in opt.initial_gammas]} | betas={[round(v, 6) for v in opt.initial_betas]}")
    print(f"Best    gammas={[round(v, 6) for v in opt.final_gammas]} | betas={[round(v, 6) for v in opt.final_betas]}")
    print(f"Circuit: depth={sim.circuit_depth} | gate_counts={sim.gate_counts}")
    print(f"Expected cut value: {sim.expected_cut:.6f} (normalized: {_fmt_ratio(sim.normalized_expected_cut)})")
    print(f"Best observed Qiskit bitstring: '{sim.best_bitstring}' -> assignment={best_ev.assignment}")
    print(f"Best observed cut value: {best_ev.cut_value:.4f} | A={best_ev.partition_a} | B={best_ev.partition_b}")
    print(f"Approximation ratio (expected / exact opt):       {_fmt_ratio(opt.approximation_ratio_expected)}")
    print(f"Approximation ratio (best bitstring / exact opt): {_fmt_ratio(opt.approximation_ratio_best_bitstring)}")
    print(f"Total optimization elapsed: {opt.elapsed_seconds:.6f}s")

    print()
    print("Top output states (Qiskit little-endian bitstring: prob):")
    top_items = sorted(sim.distribution.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    for bitstring, prob in top_items:
        if sim.counts is not None:
            print(f"  {bitstring}: {prob:.4f} (count={sim.counts[bitstring]})")
        else:
            print(f"  {bitstring}: {prob:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _run_demo(args)
    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
