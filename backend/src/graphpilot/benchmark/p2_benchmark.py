"""Gate 10 Parts F & G: Diversity-aware ML selection and 4-method p=2 equal-budget benchmark."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon

from graphpilot.baselines.brute_force import solve_maxcut_exact
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import GeneratedGraph
from graphpilot.data.serialization import canonical_graph_dict
from graphpilot.ml.eval_ledger import BETA_DOMAIN, GAMMA_SCALED_DOMAIN
from graphpilot.ml.p2_dataset import (
    P2ParameterCandidate,
    generate_fresh_p2_graphs,
    generate_sobol_p2_candidates,
    load_excluded_graph_ids,
)
from graphpilot.ml.p2_training import build_p2_candidate_feature_matrix, load_p2_model_artifact
from graphpilot.qaoa.simulator import simulate_qaoa


P2_POOL_SIZE = 128
P2_BENCHMARK_BUDGET = 16
P2_TRIAL_SEEDS = (101, 202, 303)
DIVERSITY_SHORTLIST_SIZE = 48
DIVERSITY_WEIGHT = 0.35


class _BudgetExhausted(Exception):
    """Raised internally when COBYLA reaches its hard simulator evaluation cap."""


def _normalize_p2_coords(candidates: Sequence[P2ParameterCandidate]) -> np.ndarray:
    """Normalize 4D p=2 parameters into [0, 1]^4 using documented search bounds."""
    g_span = GAMMA_SCALED_DOMAIN[1] - GAMMA_SCALED_DOMAIN[0]
    b_span = BETA_DOMAIN[1] - BETA_DOMAIN[0]
    coords = np.empty((len(candidates), 4), dtype=float)
    for i, c in enumerate(candidates):
        coords[i, 0] = (c.gamma_scaled_1 - GAMMA_SCALED_DOMAIN[0]) / g_span
        coords[i, 1] = (c.beta_1 - BETA_DOMAIN[0]) / b_span
        coords[i, 2] = (c.gamma_scaled_2 - GAMMA_SCALED_DOMAIN[0]) / g_span
        coords[i, 3] = (c.beta_2 - BETA_DOMAIN[0]) / b_span
    return coords


def select_diversity_aware_p2(
    candidates: Sequence[P2ParameterCandidate],
    preds: np.ndarray,
    *,
    budget: int = P2_BENCHMARK_BUDGET,
    shortlist_size: int = DIVERSITY_SHORTLIST_SIZE,
    diversity_weight: float = DIVERSITY_WEIGHT,
) -> list[int]:
    """Select ``budget`` candidates balancing predicted score and 4D parameter diversity.

    Rule:
      1. Rank all candidates descending by predicted normalized expected cut.
      2. Retain top ``shortlist_size`` (default 48 of 128).
      3. Min-max normalize shortlist predictions to [0, 1] and normalize all 4 coordinates
         to [0, 1]^4.
      4. Start with the highest-predicted candidate.
      5. Iteratively select the candidate maximizing:
         ``(1 - w) * norm_pred(c) + w * (min_dist(c, selected) / sqrt(4))``
         where ``w = diversity_weight`` (default 0.35) and ``sqrt(4) = 2.0``.
    """
    if budget <= 0 or budget > len(candidates):
        raise ValueError(f"Invalid budget {budget} for pool size {len(candidates)}.")
    k_short = max(budget, min(shortlist_size, len(candidates)))
    order = np.argsort(-preds, kind="mergesort")
    shortlist = [int(i) for i in order[:k_short]]

    short_preds = preds[shortlist]
    p_min = float(np.min(short_preds))
    p_max = float(np.max(short_preds))
    p_span = p_max - p_min
    norm_preds = {
        idx: ((float(preds[idx]) - p_min) / p_span if p_span > 1e-12 else 1.0)
        for idx in shortlist
    }

    coords = _normalize_p2_coords(candidates)
    selected: list[int] = [shortlist[0]]
    remaining = set(shortlist[1:])
    max_dist = 2.0  # sqrt(4) in [0, 1]^4

    while len(selected) < budget and remaining:
        sel_coords = coords[selected]
        best_idx = -1
        best_score = -float("inf")
        for idx in sorted(remaining):
            dists = np.linalg.norm(sel_coords - coords[idx], axis=1)
            min_dist_norm = float(np.min(dists)) / max_dist
            score = (1.0 - diversity_weight) * norm_preds[idx] + diversity_weight * min_dist_norm
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


def _evaluate_selected_p2(
    generated: GeneratedGraph,
    mean_weight: float,
    candidates: Sequence[P2ParameterCandidate],
    selected_indices: Sequence[int],
    preds: np.ndarray | None,
) -> tuple[list[dict[str, Any]], float]:
    sim_seconds = 0.0
    eval_records: list[dict[str, Any]] = []
    for rank, idx in enumerate(selected_indices):
        cand = candidates[idx]
        g1 = cand.gamma_scaled_1 / mean_weight
        g2 = cand.gamma_scaled_2 / mean_weight
        sim = simulate_qaoa(
            generated.graph,
            [g1, g2],
            [cand.beta_1, cand.beta_2],
            p=2,
            mode="ideal",
            seed=None,
        )
        sim_seconds += sim.elapsed_seconds
        eval_records.append(
            {
                "eval_order": rank,
                "candidate_index": cand.candidate_index,
                "gamma_scaled_1": float(cand.gamma_scaled_1),
                "beta_1": float(cand.beta_1),
                "gamma_scaled_2": float(cand.gamma_scaled_2),
                "beta_2": float(cand.beta_2),
                "predicted_normalized_expected_cut": float(preds[idx]) if preds is not None else None,
                "observed_expected_cut": float(sim.expected_cut),
                "observed_normalized_expected_cut": float(sim.expected_cut / sim.total_weight),
                "simulator_elapsed_seconds": float(sim.elapsed_seconds),
            }
        )
    return eval_records, sim_seconds


def run_p2_cobyla_capped(
    generated: GeneratedGraph,
    descriptors: dict[str, Any],
    *,
    seed: int,
    budget: int = P2_BENCHMARK_BUDGET,
) -> dict[str, Any]:
    """Method D: Random-start COBYLA for p=2 with a genuine hard cap of ``budget`` evals."""
    t_start = time.perf_counter()
    mean_weight = float(descriptors["mean_weight"])
    rng = np.random.default_rng(int(seed))
    x0 = np.array(
        [
            rng.uniform(*GAMMA_SCALED_DOMAIN),
            rng.uniform(*BETA_DOMAIN),
            rng.uniform(*GAMMA_SCALED_DOMAIN),
            rng.uniform(*BETA_DOMAIN),
        ],
        dtype=float,
    )

    eval_records: list[dict[str, Any]] = []
    sim_seconds = 0.0

    def objective(theta: np.ndarray) -> float:
        nonlocal sim_seconds
        if len(eval_records) >= budget:
            raise _BudgetExhausted()
        gs1 = float(np.clip(theta[0], *GAMMA_SCALED_DOMAIN))
        b1 = float(np.clip(theta[1], *BETA_DOMAIN))
        gs2 = float(np.clip(theta[2], *GAMMA_SCALED_DOMAIN))
        b2 = float(np.clip(theta[3], *BETA_DOMAIN))
        g1 = gs1 / mean_weight
        g2 = gs2 / mean_weight

        sim = simulate_qaoa(generated.graph, [g1, g2], [b1, b2], p=2, mode="ideal", seed=None)
        sim_seconds += sim.elapsed_seconds
        eval_records.append(
            {
                "eval_order": len(eval_records),
                "gamma_scaled_1": gs1,
                "beta_1": b1,
                "gamma_scaled_2": gs2,
                "beta_2": b2,
                "observed_expected_cut": float(sim.expected_cut),
                "observed_normalized_expected_cut": float(sim.expected_cut / sim.total_weight),
                "simulator_elapsed_seconds": float(sim.elapsed_seconds),
            }
        )
        return -sim.expected_cut

    try:
        minimize(objective, x0, method="COBYLA", options={"maxiter": int(budget)})
    except _BudgetExhausted:
        pass

    best_rec = max(eval_records, key=lambda r: r["observed_expected_cut"])
    total_seconds = time.perf_counter() - t_start
    return {
        "method": "cobyla_budget16",
        "n_evaluations": len(eval_records),
        "best_observed_expected_cut": best_rec["observed_expected_cut"],
        "best_observed_normalized_expected_cut": best_rec["observed_normalized_expected_cut"],
        "simulator_seconds": sim_seconds,
        "total_seconds": total_seconds,
    }


def _paired_summary(diffs: np.ndarray, *, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    n = len(diffs)
    boots = np.array([np.mean(diffs[rng.integers(0, n, size=n)]) for _ in range(2000)], dtype=float)
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    if np.all(np.abs(diffs) < 1e-12):
        p_val = 1.0
    else:
        _, p_val = wilcoxon(diffs, zero_method="wilcox")
    return {
        "n_graphs": int(n),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wilcoxon_p_value": float(p_val),
        "wins": int(np.sum(diffs > 1e-12)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
        "losses": int(np.sum(diffs < -1e-12)),
    }


def run_p2_benchmark(
    *,
    model_path: str | Path = Path("data/ml_p2_artifacts/models/extra_trees_p2.joblib"),
    output_dir: str | Path = Path("data/gate10_p2_benchmark"),
    n_per_family: int = 10,
    seeds: Sequence[int] = P2_TRIAL_SEEDS,
    pool_size: int = P2_POOL_SIZE,
    budget: int = P2_BENCHMARK_BUDGET,
) -> dict[str, Any]:
    """Run the 60-graph x 3-seed x 4-method equal-budget p=2 benchmark."""
    artifact = load_p2_model_artifact(model_path)
    model = artifact["pipeline"]

    excluded = load_excluded_graph_ids(
        extra_paths=[
            Path("data/p2_dataset_manifest.json"),
            Path("data/qaoa_p2_parameter_evaluations.jsonl"),
        ]
    )
    graphs, exclusions = generate_fresh_p2_graphs(
        n_per_family=n_per_family,
        min_nodes=8,
        max_nodes=12,
        excluded_ids=excluded,
        seed_base=40000,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_path = out_root / "raw_trial_results.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    t_bench_start = time.perf_counter()
    graph_records: list[dict[str, Any]] = []
    method_names = ("ml_greedy_top16", "random_top16", "ml_diversity_top16", "cobyla_budget16")
    per_graph_means: dict[str, dict[str, list[float]]] = {m: {} for m in method_names}
    per_family_vals: dict[str, dict[str, list[float]]] = {}
    all_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in method_names}

    with raw_path.open("a", encoding="utf-8") as raw_fh:
        for gen in graphs:
            desc = extract_descriptors(gen.graph).to_dict()
            exact = solve_maxcut_exact(gen.graph)
            exact_norm = exact.optimal_cut / gen.graph.total_weight
            graph_records.append(
                {
                    "graph_id": gen.graph_id,
                    "family": gen.family,
                    "n_nodes": gen.graph.n_nodes,
                    "n_edges": gen.graph.n_edges,
                    "exact_optimum": exact.optimal_cut,
                    "canonical_graph": canonical_graph_dict(gen.graph),
                }
            )
            per_family_vals.setdefault(gen.family, {m: [] for m in method_names})
            for m in method_names:
                per_graph_means[m].setdefault(gen.graph_id, [])

            for seed in seeds:
                candidates = generate_sobol_p2_candidates(pool_size, seed=int(seed))
                X = build_p2_candidate_feature_matrix(gen.family, desc, candidates)

                # Method A: Greedy ML Top-16
                t_a = time.perf_counter()
                preds = np.asarray(model.predict(X), dtype=float)
                greedy_idx = [int(i) for i in np.argsort(-preds, kind="mergesort")[:budget]]
                evals_a, sim_a = _evaluate_selected_p2(gen, float(desc["mean_weight"]), candidates, greedy_idx, preds)
                best_a = max(evals_a, key=lambda r: r["observed_expected_cut"])
                res_a = {
                    "method": "ml_greedy_top16",
                    "n_evaluations": len(evals_a),
                    "best_observed_expected_cut": best_a["observed_expected_cut"],
                    "best_observed_normalized_expected_cut": best_a["observed_normalized_expected_cut"],
                    "simulator_seconds": sim_a,
                    "total_seconds": time.perf_counter() - t_a,
                }

                # Method B: Random Top-16
                t_b = time.perf_counter()
                rng_b = np.random.default_rng(int(seed) + 7919)
                rnd_idx = sorted(int(i) for i in rng_b.choice(len(candidates), size=budget, replace=False))
                evals_b, sim_b = _evaluate_selected_p2(gen, float(desc["mean_weight"]), candidates, rnd_idx, None)
                best_b = max(evals_b, key=lambda r: r["observed_expected_cut"])
                res_b = {
                    "method": "random_top16",
                    "n_evaluations": len(evals_b),
                    "best_observed_expected_cut": best_b["observed_expected_cut"],
                    "best_observed_normalized_expected_cut": best_b["observed_normalized_expected_cut"],
                    "simulator_seconds": sim_b,
                    "total_seconds": time.perf_counter() - t_b,
                }

                # Method C: Diversity-Aware ML Top-16
                t_c = time.perf_counter()
                div_idx = select_diversity_aware_p2(candidates, preds, budget=budget)
                evals_c, sim_c = _evaluate_selected_p2(gen, float(desc["mean_weight"]), candidates, div_idx, preds)
                best_c = max(evals_c, key=lambda r: r["observed_expected_cut"])
                res_c = {
                    "method": "ml_diversity_top16",
                    "n_evaluations": len(evals_c),
                    "best_observed_expected_cut": best_c["observed_expected_cut"],
                    "best_observed_normalized_expected_cut": best_c["observed_normalized_expected_cut"],
                    "simulator_seconds": sim_c,
                    "total_seconds": time.perf_counter() - t_c,
                }

                # Method D: Random-Start COBYLA (hard cap 16)
                res_d = run_p2_cobyla_capped(gen, desc, seed=int(seed), budget=budget)

                for res in (res_a, res_b, res_c, res_d):
                    m = res["method"]
                    norm_val = float(res["best_observed_normalized_expected_cut"])
                    approx = float(res["best_observed_expected_cut"] / exact.optimal_cut)
                    gap = float(exact_norm - norm_val)
                    row = {
                        "graph_id": gen.graph_id,
                        "family": gen.family,
                        "n_nodes": gen.graph.n_nodes,
                        "seed": int(seed),
                        "method": m,
                        "n_evaluations": int(res["n_evaluations"]),
                        "best_norm_expected_cut": norm_val,
                        "expected_approximation_ratio": approx,
                        "normalized_optimality_gap": gap,
                        "simulator_seconds": float(res["simulator_seconds"]),
                        "total_seconds": float(res["total_seconds"]),
                    }
                    raw_fh.write(json.dumps(row) + "\n")
                    all_rows[m].append(row)
                    per_graph_means[m][gen.graph_id].append(norm_val)
                    per_family_vals[gen.family][m].append(norm_val)

    summary_by_method = []
    for m in method_names:
        rows = all_rows[m]
        vals = np.array([r["best_norm_expected_cut"] for r in rows], dtype=float)
        approx = np.array([r["expected_approximation_ratio"] for r in rows], dtype=float)
        gaps = np.array([r["normalized_optimality_gap"] for r in rows], dtype=float)
        evals = np.array([r["n_evaluations"] for r in rows], dtype=float)
        times = np.array([r["total_seconds"] for r in rows], dtype=float)
        summary_by_method.append(
            {
                "method": m,
                "n_trials": len(rows),
                "mean_best_norm_expected_cut": float(np.mean(vals)),
                "median_best_norm_expected_cut": float(np.median(vals)),
                "mean_expected_approximation_ratio": float(np.mean(approx)),
                "mean_normalized_optimality_gap": float(np.mean(gaps)),
                "mean_evaluations": float(np.mean(evals)),
                "max_evaluations": int(np.max(evals)),
                "mean_total_seconds": float(np.mean(times)),
            }
        )

    gids = [g["graph_id"] for g in graph_records]
    gmean = {m: np.array([np.mean(per_graph_means[m][gid]) for gid in gids], dtype=float) for m in method_names}

    paired = {
        "ml_greedy_minus_random": _paired_summary(gmean["ml_greedy_top16"] - gmean["random_top16"]),
        "ml_diversity_minus_random": _paired_summary(gmean["ml_diversity_top16"] - gmean["random_top16"]),
        "ml_diversity_minus_ml_greedy": _paired_summary(gmean["ml_diversity_top16"] - gmean["ml_greedy_top16"]),
        "ml_greedy_minus_cobyla": _paired_summary(gmean["ml_greedy_top16"] - gmean["cobyla_budget16"]),
        "ml_diversity_minus_cobyla": _paired_summary(gmean["ml_diversity_top16"] - gmean["cobyla_budget16"]),
    }

    per_family_summary = {
        fam: {m: float(np.mean(per_family_vals[fam][m])) for m in method_names}
        for fam in sorted(per_family_vals)
    }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "qaoa_p": 2,
        "n_unique_graphs": len(graphs),
        "overlap_with_prior_gates": 0,
        "excluded_attempts_count": len(exclusions),
        "trial_seeds": [int(s) for s in seeds],
        "candidate_pool_size": int(pool_size),
        "budget_per_method": int(budget),
        "diversity_config": {
            "shortlist_size": DIVERSITY_SHORTLIST_SIZE,
            "diversity_weight": DIVERSITY_WEIGHT,
            "formula": "(1 - w) * norm_pred + w * (min_dist_4d / 2.0)",
        },
        "total_wall_seconds": round(time.perf_counter() - t_bench_start, 2),
        "summary_by_method": summary_by_method,
        "paired_comparisons": paired,
        "per_family_mean_norm_expected_cut": per_family_summary,
    }
    (out_root / "benchmark_graph_manifest.json").write_text(
        json.dumps({"graphs": graph_records}, indent=2), encoding="utf-8"
    )
    (out_root / "aggregated_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
