"""Statistical aggregation and paired uncertainty estimates for Gate 6."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import wilcoxon


METHODS = ("ml_guided_top8", "random_top8", "cobyla_budget8")
OPTIMUM_TOL = 1e-4


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired mean difference, 95% bootstrap CI, and Wilcoxon p-value."""
    rng = np.random.default_rng(int(seed))
    n = len(diffs)
    boot_means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means[i] = sample.mean()
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    wilcox_p: float | None = None
    if n >= 1 and not np.allclose(diffs, 0.0, atol=1e-12):
        stat = wilcoxon(diffs)
        wilcox_p = float(stat.pvalue) if math.isfinite(float(stat.pvalue)) else None

    return {
        "n_graphs": int(n),
        "mean_diff": float(diffs.mean()),
        "median_diff": float(np.median(diffs)),
        "std_diff": float(diffs.std(ddof=1)) if n > 1 else 0.0,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wilcoxon_p_value": wilcox_p,
        "wins": int(np.sum(diffs > 1e-9)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-9)),
        "losses": int(np.sum(diffs < -1e-9)),
    }


def aggregate_benchmark_results(
    trial_rows: Sequence[dict[str, Any]],
    *,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Aggregate raw Gate 6 trial rows into summary metrics, per-family stats, and paired CIs."""
    by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in METHODS}
    for row in trial_rows:
        if row["method"] in by_method:
            by_method[row["method"]].append(row)

    summary_by_method: dict[str, dict[str, Any]] = {}
    for m, rows in by_method.items():
        norm_cuts = np.array([r["best_observed_normalized_expected_cut"] for r in rows], dtype=float)
        approx_ratios = np.array([r["expected_approximation_ratio"] for r in rows], dtype=float)
        gaps = np.array([r["normalized_optimality_gap"] for r in rows], dtype=float)
        successes = np.array([1.0 if r["reached_optimum"] else 0.0 for r in rows], dtype=float)
        evals = np.array([r["n_evaluations"] for r in rows], dtype=float)
        total_t = np.array([r["total_seconds"] for r in rows], dtype=float)
        sim_t = np.array([r["simulator_seconds"] for r in rows], dtype=float)
        inf_t = np.array([r["inference_seconds"] for r in rows], dtype=float)

        summary_by_method[m] = {
            "n_trials": len(rows),
            "mean_best_normalized_expected_cut": float(norm_cuts.mean()),
            "median_best_normalized_expected_cut": float(np.median(norm_cuts)),
            "mean_expected_approximation_ratio": float(approx_ratios.mean()),
            "median_expected_approximation_ratio": float(np.median(approx_ratios)),
            "mean_normalized_optimality_gap": float(gaps.mean()),
            "median_normalized_optimality_gap": float(np.median(gaps)),
            "success_rate": float(successes.mean()),
            "mean_evaluations": float(evals.mean()),
            "total_evaluations": int(evals.sum()),
            "mean_total_seconds": float(total_t.mean()),
            "mean_simulator_seconds": float(sim_t.mean()),
            "mean_inference_seconds": float(inf_t.mean()),
        }

    # Graph-level averaging (60 independent graph units) for valid paired inference
    graph_means: dict[tuple[str, str], float] = {}
    graph_family: dict[str, str] = {}
    for row in trial_rows:
        gid = row["graph_id"]
        graph_family[gid] = row["graph_family"]
    for gid in sorted(graph_family.keys()):
        for m in METHODS:
            vals = [r["best_observed_normalized_expected_cut"] for r in by_method[m] if r["graph_id"] == gid]
            graph_means[(gid, m)] = float(np.mean(vals))

    gids_sorted = sorted(graph_family.keys())
    paired_comparisons: dict[str, dict[str, Any]] = {}
    for a, b, label in (
        ("ml_guided_top8", "random_top8", "ml_minus_random"),
        ("ml_guided_top8", "cobyla_budget8", "ml_minus_cobyla"),
        ("random_top8", "cobyla_budget8", "random_minus_cobyla"),
    ):
        diffs = np.array([graph_means[(gid, a)] - graph_means[(gid, b)] for gid in gids_sorted], dtype=float)
        paired_comparisons[label] = _paired_bootstrap_ci(diffs, seed=bootstrap_seed)

    # Per-family breakdown
    families = sorted(set(graph_family.values()))
    per_family: dict[str, dict[str, Any]] = {}
    for fam in families:
        per_family[fam] = {}
        for m in METHODS:
            rows = [r for r in by_method[m] if r["graph_family"] == fam]
            norm_cuts = np.array([r["best_observed_normalized_expected_cut"] for r in rows], dtype=float)
            gaps = np.array([r["normalized_optimality_gap"] for r in rows], dtype=float)
            successes = np.array([1.0 if r["reached_optimum"] else 0.0 for r in rows], dtype=float)
            per_family[fam][m] = {
                "n_trials": len(rows),
                "mean_best_normalized_expected_cut": float(norm_cuts.mean()),
                "mean_normalized_optimality_gap": float(gaps.mean()),
                "success_rate": float(successes.mean()),
            }

    return {
        "optimum_tolerance": OPTIMUM_TOL,
        "summary_by_method": summary_by_method,
        "paired_graph_level_comparisons": paired_comparisons,
        "per_family": per_family,
        "graph_level_values": {
            gid: {
                "family": graph_family[gid],
                **{m: graph_means[(gid, m)] for m in METHODS},
            }
            for gid in gids_sorted
        },
    }
