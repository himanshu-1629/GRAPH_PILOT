"""QAOA optimization service wrapping existing GraphPilot simulator & optimizer."""

from __future__ import annotations

from graphpilot.api.schemas.qaoa import QaoaOptimizeRequest, QaoaOptimizeResponse
from graphpilot.api.services.graph_service import build_graph_from_input
from graphpilot.baselines.brute_force import MAX_BRUTE_FORCE_NODES, solve_maxcut_exact
from graphpilot.data.serialization import graph_fingerprint
from graphpilot.qaoa.optimizer import optimize_qaoa


def run_qaoa_optimization_service(req: QaoaOptimizeRequest) -> QaoaOptimizeResponse:
    if req.mode == "ideal" and req.shots is not None:
        raise ValueError("shots must be omitted (null) when mode='ideal'.")
    if req.mode == "sampled" and req.shots is None:
        raise ValueError("shots (128..8192) is required when mode='sampled'.")

    spec = build_graph_from_input(req.graph)
    if spec.n_edges == 0:
        raise ValueError("QAOA optimization requires at least one edge for normalized scoring.")

    exact = solve_maxcut_exact(spec) if spec.n_nodes <= MAX_BRUTE_FORCE_NODES else None
    opt = optimize_qaoa(
        spec,
        p=req.p,
        mode=req.mode,
        shots=req.shots,
        seed=req.seed,
        maxiter=req.maxiter,
        exact_optimum=None if exact is None else exact.optimal_cut,
    )
    sim = opt.final_simulation
    best_ev = sim.best_cut_eval
    top_dist = dict(sorted(sim.distribution.items(), key=lambda kv: (-kv[1], kv[0]))[:16])

    return QaoaOptimizeResponse(
        result_type="local_qaoa_simulation",
        graph_id=graph_fingerprint(spec),
        p=int(opt.p),
        mode=opt.mode,
        shots=sim.shots,
        seed=opt.seed,
        optimizer_name=opt.optimizer_name,
        maxiter=int(opt.maxiter),
        evaluation_count=int(opt.n_evaluations),
        optimizer_success=bool(opt.success),
        optimizer_message=str(opt.message),
        initial_gammas=[float(v) for v in opt.initial_gammas],
        initial_betas=[float(v) for v in opt.initial_betas],
        final_gammas=[float(v) for v in opt.final_gammas],
        final_betas=[float(v) for v in opt.final_betas],
        best_expected_cut=float(sim.expected_cut),
        total_weight=float(sim.total_weight),
        normalized_expected_cut=float(sim.normalized_expected_cut or 0.0),
        selected_bitstring=str(sim.best_bitstring),
        decoded_assignment=list(best_ev.assignment),
        partition_a=list(best_ev.partition_a),
        partition_b=list(best_ev.partition_b),
        actual_selected_cut_value=float(best_ev.cut_value),
        exact_optimum_reference=None if exact is None else float(exact.optimal_cut),
        expected_approximation_ratio=opt.approximation_ratio_expected,
        selected_solution_approximation_ratio=opt.approximation_ratio_best_bitstring,
        circuit_depth=int(sim.circuit_depth),
        gate_counts={str(k): int(v) for k, v in sim.gate_counts.items()},
        top_distribution={str(k): float(v) for k, v in top_dist.items()},
        execution_duration_seconds=float(opt.elapsed_seconds),
    )
