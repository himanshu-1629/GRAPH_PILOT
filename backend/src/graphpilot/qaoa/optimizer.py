"""Classical parameter optimization for QAOA using SciPy COBYLA."""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from graphpilot.graph import GraphSpec
from graphpilot.maxcut import compute_approximation_ratio
from graphpilot.qaoa.circuit import validate_qaoa_parameters
from graphpilot.qaoa.results import (
    OptimizationResult,
    OptimizationTracePoint,
    SimulationMode,
)
from graphpilot.qaoa.simulator import simulate_qaoa


def optimize_qaoa(
    graph: GraphSpec,
    *,
    p: int = 1,
    mode: SimulationMode = "ideal",
    shots: int | None = None,
    seed: int | None = 42,
    maxiter: int = 40,
    initial_gammas: Sequence[float] | None = None,
    initial_betas: Sequence[float] | None = None,
    exact_optimum: float | None = None,
) -> OptimizationResult:
    """Optimize QAOA parameters using SciPy COBYLA to maximize expected cut value.

    Minimizes ``-expected_cut`` over ``theta = [gamma_1..gamma_p, beta_1..beta_p]``.
    Records every objective evaluation in ``trace``. When ``initial_gammas`` /
    ``initial_betas`` are omitted, initial points are sampled reproducibly using
    ``np.random.default_rng(seed)`` from ``gamma in [0, pi]`` and ``beta in [0, pi/2]``.
    """
    if maxiter <= 0:
        raise ValueError(f"maxiter must be positive, got {maxiter!r}.")
    if mode not in ("ideal", "sampled"):
        raise ValueError(f"Unknown simulation mode {mode!r}. Expected 'ideal' or 'sampled'.")

    rng = np.random.default_rng(seed)
    if initial_gammas is None:
        init_g = tuple(float(x) for x in rng.uniform(0.0, math.pi, size=p))
    else:
        init_g = tuple(float(x) for x in initial_gammas)

    if initial_betas is None:
        init_b = tuple(float(x) for x in rng.uniform(0.0, 0.5 * math.pi, size=p))
    else:
        init_b = tuple(float(x) for x in initial_betas)

    init_g, init_b = validate_qaoa_parameters(init_g, init_b, p=p)
    x0 = np.array(init_g + init_b, dtype=float)

    trace: list[OptimizationTracePoint] = []
    opt_start = time.perf_counter()

    def objective(theta: np.ndarray) -> float:
        gammas = tuple(float(v) for v in theta[:p])
        betas = tuple(float(v) for v in theta[p:])
        eval_seed = None if seed is None else int(seed)
        sim = simulate_qaoa(
            graph,
            gammas,
            betas,
            p=p,
            mode=mode,
            shots=shots,
            seed=eval_seed,
        )
        point = OptimizationTracePoint(
            eval_index=len(trace),
            gammas=gammas,
            betas=betas,
            expected_cut=sim.expected_cut,
            normalized_expected_cut=sim.normalized_expected_cut,
            elapsed_seconds=sim.elapsed_seconds,
        )
        trace.append(point)
        return -sim.expected_cut

    scipy_result = minimize(
        objective,
        x0,
        method="COBYLA",
        options={"maxiter": int(maxiter)},
    )

    if not trace:
        raise RuntimeError("Optimizer finished without recording any objective evaluations.")

    best_point = max(trace, key=lambda pt: pt.expected_cut)
    final_sim = simulate_qaoa(
        graph,
        best_point.gammas,
        best_point.betas,
        p=p,
        mode=mode,
        shots=shots,
        seed=None if seed is None else int(seed),
    )
    total_elapsed = time.perf_counter() - opt_start

    return OptimizationResult(
        graph_name=graph.name,
        mode=mode,
        p=p,
        optimizer_name="COBYLA",
        seed=seed,
        shots=final_sim.shots,
        maxiter=int(maxiter),
        initial_gammas=init_g,
        initial_betas=init_b,
        final_gammas=best_point.gammas,
        final_betas=best_point.betas,
        final_simulation=final_sim,
        best_trace_point=best_point,
        trace=tuple(trace),
        n_evaluations=len(trace),
        success=bool(scipy_result.success),
        message=str(scipy_result.message),
        elapsed_seconds=total_elapsed,
        approximation_ratio_expected=compute_approximation_ratio(
            final_sim.expected_cut, exact_optimum
        ),
        approximation_ratio_best_bitstring=compute_approximation_ratio(
            final_sim.best_cut_eval.cut_value, exact_optimum
        ),
    )
