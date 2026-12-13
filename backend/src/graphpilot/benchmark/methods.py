"""The three equal-budget QAOA parameter-selection methods for Gate 6."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from graphpilot.data.generator import GeneratedGraph
from graphpilot.ml.eval_ledger import BETA_DOMAIN, GAMMA_SCALED_DOMAIN, ParameterCandidate
from graphpilot.ml.features import DESCRIPTOR_FEATURES, NUMERIC_FEATURES
from graphpilot.qaoa.simulator import simulate_qaoa


CANDIDATE_POOL_SIZE = 64
BENCHMARK_BUDGET = 8


def _build_candidate_feature_matrix(
    graph_family: str,
    descriptors: dict[str, Any],
    candidates: Sequence[ParameterCandidate],
) -> np.ndarray:
    """Construct the exact Gate 5 feature matrix (17 numeric + 1 categorical family)."""
    n_num = len(NUMERIC_FEATURES)
    arr = np.empty((len(candidates), n_num + 1), dtype=object)
    desc_vals = [float(descriptors[feat]) for feat in DESCRIPTOR_FEATURES]
    for i, cand in enumerate(candidates):
        arr[i, : len(DESCRIPTOR_FEATURES)] = desc_vals
        arr[i, len(DESCRIPTOR_FEATURES)] = float(cand.gamma_scaled)
        arr[i, len(DESCRIPTOR_FEATURES) + 1] = float(cand.beta)
        arr[i, len(DESCRIPTOR_FEATURES) + 2] = 1.0  # qaoa_p
        arr[i, n_num] = str(graph_family)
    return arr


def run_ml_guided_topk(
    generated: GeneratedGraph,
    descriptors: dict[str, Any],
    candidates: Sequence[ParameterCandidate],
    model: Any,
    *,
    budget: int = BENCHMARK_BUDGET,
) -> dict[str, Any]:
    """Method A: Rank candidate pool with frozen ML model, simulate top ``budget``."""
    t_start = time.perf_counter()
    mean_weight = float(descriptors["mean_weight"])

    t_inf_start = time.perf_counter()
    X = _build_candidate_feature_matrix(generated.family, descriptors, candidates)
    preds = np.asarray(model.predict(X), dtype=float)
    order = np.argsort(-preds, kind="mergesort")
    selected_indices = [int(i) for i in order[:budget]]
    inference_seconds = time.perf_counter() - t_inf_start

    sim_seconds = 0.0
    eval_records: list[dict[str, Any]] = []
    for rank, idx in enumerate(selected_indices):
        cand = candidates[idx]
        gamma = cand.gamma_scaled / mean_weight
        sim = simulate_qaoa(generated.graph, [gamma], [cand.beta], p=1, mode="ideal", seed=None)
        sim_seconds += sim.elapsed_seconds
        eval_records.append(
            {
                "eval_order": rank,
                "candidate_index": cand.candidate_index,
                "candidate_id": cand.candidate_id,
                "gamma_scaled": float(cand.gamma_scaled),
                "beta": float(cand.beta),
                "gamma": float(gamma),
                "predicted_normalized_expected_cut": float(preds[idx]),
                "observed_expected_cut": float(sim.expected_cut),
                "observed_normalized_expected_cut": float(sim.expected_cut / sim.total_weight),
                "simulator_elapsed_seconds": float(sim.elapsed_seconds),
            }
        )

    best_rec = max(eval_records, key=lambda r: r["observed_expected_cut"])
    total_seconds = time.perf_counter() - t_start

    return {
        "method": "ml_guided_top8",
        "selected_candidate_indices": selected_indices,
        "n_evaluations": len(eval_records),
        "best_observed_expected_cut": best_rec["observed_expected_cut"],
        "best_observed_normalized_expected_cut": best_rec["observed_normalized_expected_cut"],
        "best_gamma_scaled": best_rec["gamma_scaled"],
        "best_beta": best_rec["beta"],
        "best_gamma": best_rec["gamma"],
        "inference_seconds": inference_seconds,
        "selection_seconds": inference_seconds,
        "simulator_seconds": sim_seconds,
        "total_seconds": total_seconds,
        "evaluations": eval_records,
    }


def run_random_topk(
    generated: GeneratedGraph,
    descriptors: dict[str, Any],
    candidates: Sequence[ParameterCandidate],
    *,
    selection_seed: int,
    budget: int = BENCHMARK_BUDGET,
) -> dict[str, Any]:
    """Method B: Uniformly sample ``budget`` candidates without replacement and simulate."""
    t_start = time.perf_counter()
    mean_weight = float(descriptors["mean_weight"])

    t_sel_start = time.perf_counter()
    rng = np.random.default_rng(int(selection_seed))
    selected_indices = sorted(int(i) for i in rng.choice(len(candidates), size=budget, replace=False))
    selection_seconds = time.perf_counter() - t_sel_start

    sim_seconds = 0.0
    eval_records: list[dict[str, Any]] = []
    for rank, idx in enumerate(selected_indices):
        cand = candidates[idx]
        gamma = cand.gamma_scaled / mean_weight
        sim = simulate_qaoa(generated.graph, [gamma], [cand.beta], p=1, mode="ideal", seed=None)
        sim_seconds += sim.elapsed_seconds
        eval_records.append(
            {
                "eval_order": rank,
                "candidate_index": cand.candidate_index,
                "candidate_id": cand.candidate_id,
                "gamma_scaled": float(cand.gamma_scaled),
                "beta": float(cand.beta),
                "gamma": float(gamma),
                "predicted_normalized_expected_cut": None,
                "observed_expected_cut": float(sim.expected_cut),
                "observed_normalized_expected_cut": float(sim.expected_cut / sim.total_weight),
                "simulator_elapsed_seconds": float(sim.elapsed_seconds),
            }
        )

    best_rec = max(eval_records, key=lambda r: r["observed_expected_cut"])
    total_seconds = time.perf_counter() - t_start

    return {
        "method": "random_top8",
        "selection_seed": int(selection_seed),
        "selected_candidate_indices": selected_indices,
        "n_evaluations": len(eval_records),
        "best_observed_expected_cut": best_rec["observed_expected_cut"],
        "best_observed_normalized_expected_cut": best_rec["observed_normalized_expected_cut"],
        "best_gamma_scaled": best_rec["gamma_scaled"],
        "best_beta": best_rec["beta"],
        "best_gamma": best_rec["gamma"],
        "inference_seconds": 0.0,
        "selection_seconds": selection_seconds,
        "simulator_seconds": sim_seconds,
        "total_seconds": total_seconds,
        "evaluations": eval_records,
    }


class _BudgetExhausted(RuntimeError):
    """Internal control-flow signal guaranteeing hard cap on simulator evaluations."""


def run_cobyla_budgeted(
    generated: GeneratedGraph,
    descriptors: dict[str, Any],
    *,
    init_seed: int,
    budget: int = BENCHMARK_BUDGET,
) -> dict[str, Any]:
    """Method C: Random-start COBYLA strictly capped at ``budget`` real simulator calls.

    Operates in scaled coordinates ``(gamma_scaled, beta)`` clipped to the same
    ``[0, 2*pi] x [0, pi]`` domain used by the candidate pool.
    """
    t_start = time.perf_counter()
    mean_weight = float(descriptors["mean_weight"])

    t_sel_start = time.perf_counter()
    rng = np.random.default_rng(int(init_seed))
    gs0 = float(rng.uniform(GAMMA_SCALED_DOMAIN[0], GAMMA_SCALED_DOMAIN[1]))
    b0 = float(rng.uniform(BETA_DOMAIN[0], BETA_DOMAIN[1]))
    x0 = np.array([gs0, b0], dtype=float)
    init_seconds = time.perf_counter() - t_sel_start

    eval_records: list[dict[str, Any]] = []
    sim_seconds = 0.0

    def objective(theta: np.ndarray) -> float:
        nonlocal sim_seconds
        if len(eval_records) >= budget:
            raise _BudgetExhausted()
        gs = float(np.clip(theta[0], GAMMA_SCALED_DOMAIN[0], GAMMA_SCALED_DOMAIN[1]))
        b = float(np.clip(theta[1], BETA_DOMAIN[0], BETA_DOMAIN[1]))
        gamma = gs / mean_weight
        sim = simulate_qaoa(generated.graph, [gamma], [b], p=1, mode="ideal", seed=None)
        sim_seconds += sim.elapsed_seconds
        eval_records.append(
            {
                "eval_order": len(eval_records),
                "candidate_index": None,
                "candidate_id": f"cobyla_eval_{len(eval_records)}",
                "gamma_scaled": gs,
                "beta": b,
                "gamma": float(gamma),
                "predicted_normalized_expected_cut": None,
                "observed_expected_cut": float(sim.expected_cut),
                "observed_normalized_expected_cut": float(sim.expected_cut / sim.total_weight),
                "simulator_elapsed_seconds": float(sim.elapsed_seconds),
            }
        )
        return -float(sim.expected_cut)

    try:
        minimize(
            objective,
            x0,
            method="COBYLA",
            options={"maxiter": int(budget), "rhobeg": 0.5},
        )
    except _BudgetExhausted:
        pass

    best_rec = max(eval_records, key=lambda r: r["observed_expected_cut"])
    total_seconds = time.perf_counter() - t_start

    return {
        "method": "cobyla_budget8",
        "init_seed": int(init_seed),
        "initial_gamma_scaled": gs0,
        "initial_beta": b0,
        "n_evaluations": len(eval_records),
        "best_observed_expected_cut": best_rec["observed_expected_cut"],
        "best_observed_normalized_expected_cut": best_rec["observed_normalized_expected_cut"],
        "best_gamma_scaled": best_rec["gamma_scaled"],
        "best_beta": best_rec["beta"],
        "best_gamma": best_rec["gamma"],
        "inference_seconds": 0.0,
        "selection_seconds": init_seconds,
        "simulator_seconds": sim_seconds,
        "total_seconds": total_seconds,
        "evaluations": eval_records,
    }
