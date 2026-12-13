"""Read-only Gate 6 benchmark summary loader."""

from __future__ import annotations

import json
from pathlib import Path

from graphpilot.api.schemas.benchmark import (
    BenchmarkMethodSummary,
    Gate6BenchmarkSummaryResponse,
    PairedComparisonSummary,
)


GATE6_CONCLUSION = (
    "On the fresh 60-graph, p=1, ideal, 8-evaluation benchmark, both ml_guided_top8 "
    "(+0.01343, Wilcoxon p=0.0208) and random_top8 (+0.01323, p=0.0151) outperformed "
    "8-evaluation random-start COBYLA. However, greedy ml_guided_top8 did NOT show a "
    "statistically reliable overall improvement over random_top8 (+0.00020, 95% CI "
    "[-0.00918, +0.00948], p=0.5363): it led on 5 of 6 families (+0.0031 to +0.0118) "
    "but underperformed on weighted cycle graphs (-0.0334)."
)


def load_gate6_summary(aggregated_path: Path) -> Gate6BenchmarkSummaryResponse:
    if not aggregated_path.exists():
        raise FileNotFoundError("Gate 6 benchmark summary artifact is unavailable.")
    data = json.loads(aggregated_path.read_text(encoding="utf-8"))
    results = data["results"]
    suite = data["suite_summary"]
    cfg = data["trial_config"]
    model = data["frozen_model"]

    methods = [
        BenchmarkMethodSummary(method=name, **vals)
        for name, vals in results["summary_by_method"].items()
    ]
    comparisons = [
        PairedComparisonSummary(comparison=name, **vals)
        for name, vals in results["paired_graph_level_comparisons"].items()
    ]

    return Gate6BenchmarkSummaryResponse(
        read_only=True,
        frozen_model_name=str(model["model_name"]),
        frozen_model_sha256=str(model["sha256"]),
        n_unique_graphs=int(suite["n_unique_graphs"]),
        n_weighted_graphs=int(suite["n_weighted_graphs"]),
        n_unweighted_graphs=int(suite["n_unweighted_graphs"]),
        overlap_with_gate5_count=int(suite["overlap_with_gate5_count"]),
        trial_seeds=[int(s) for s in cfg["trial_seeds"]],
        candidate_pool_size=int(cfg["candidate_pool_size"]),
        budget_per_method=int(cfg["budget_per_method"]),
        total_trial_method_runs=int(cfg["total_trial_method_runs"]),
        summary_by_method=methods,
        paired_comparisons=comparisons,
        per_family=results["per_family"],
        conclusion=GATE6_CONCLUSION,
    )
