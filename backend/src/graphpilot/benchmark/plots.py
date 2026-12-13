"""Publication-style Matplotlib plots for Gate 6 (all 8 required figures)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from graphpilot.benchmark.analysis import METHODS


METHOD_LABELS = {
    "ml_guided_top8": "ML-Guided Top-8\n(Frozen ExtraTrees)",
    "random_top8": "Random Top-8",
    "cobyla_budget8": "COBYLA\n(Budget=8)",
}
METHOD_COLORS = {
    "ml_guided_top8": "#2563eb",
    "random_top8": "#64748b",
    "cobyla_budget8": "#d97706",
}


def generate_benchmark_plots(
    aggregated: dict[str, Any],
    trial_rows: list[dict[str, Any]],
    plots_dir: str | Path,
) -> list[str]:
    """Generate all 8 required Gate 6 visualizations and return their file paths."""
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})
    saved: list[str] = []

    summary = aggregated["summary_by_method"]
    labels = [METHOD_LABELS[m] for m in METHODS]
    colors = [METHOD_COLORS[m] for m in METHODS]

    # 1. Best observed normalized expected cut by method
    fig, ax = plt.subplots(figsize=(7, 4.5))
    means = [summary[m]["mean_best_normalized_expected_cut"] for m in METHODS]
    medians = [summary[m]["median_best_normalized_expected_cut"] for m in METHODS]
    x = np.arange(len(METHODS))
    w = 0.35
    ax.bar(x - w / 2, means, w, label="Mean", color=colors, alpha=0.92)
    ax.bar(x + w / 2, medians, w, label="Median", color=colors, alpha=0.5, edgecolor="black", linewidth=0.7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Best Observed Normalized Expected Cut")
    ax.set_title("Gate 6: Best Observed Normalized Expected Cut (60 Graphs × 3 Seeds)")
    ax.legend()
    p1 = out / "01_best_normalized_expected_cut.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Normalized optimality gap by method
    fig, ax = plt.subplots(figsize=(7, 4.5))
    gap_means = [summary[m]["mean_normalized_optimality_gap"] for m in METHODS]
    gap_medians = [summary[m]["median_normalized_optimality_gap"] for m in METHODS]
    ax.bar(x - w / 2, gap_means, w, label="Mean", color=colors, alpha=0.92)
    ax.bar(x + w / 2, gap_medians, w, label="Median", color=colors, alpha=0.5, edgecolor="black", linewidth=0.7)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Normalized Optimality Gap (lower is better)")
    ax.set_title("Gate 6: Normalized Optimality Gap vs Exact Brute-Force Optimum")
    ax.legend()
    p2 = out / "02_optimality_gap_by_method.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Per-family performance comparison
    per_fam = aggregated["per_family"]
    families = sorted(per_fam.keys())
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xf = np.arange(len(families))
    wf = 0.26
    for i, m in enumerate(METHODS):
        vals = [per_fam[f][m]["mean_best_normalized_expected_cut"] for f in families]
        ax.bar(xf + (i - 1) * wf, vals, wf, label=METHOD_LABELS[m].replace("\n", " "), color=METHOD_COLORS[m])
    ax.set_xticks(xf, [f.replace("_", "\n") for f in families])
    ax.set_ylabel("Mean Best Normalized Expected Cut")
    ax.set_title("Gate 6: Per-Family Performance Comparison (10 Fresh Graphs per Family)")
    ax.legend()
    p3 = out / "03_per_family_comparison.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Paired performance difference plot (95% bootstrap CI)
    paired = aggregated["paired_graph_level_comparisons"]
    pair_keys = ["ml_minus_random", "ml_minus_cobyla", "random_minus_cobyla"]
    pair_labels = ["ML − Random", "ML − COBYLA", "Random − COBYLA"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xp = np.arange(len(pair_keys))
    p_means = [paired[k]["mean_diff"] for k in pair_keys]
    p_low = [paired[k]["mean_diff"] - paired[k]["ci95_low"] for k in pair_keys]
    p_high = [paired[k]["ci95_high"] - paired[k]["mean_diff"] for k in pair_keys]
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.errorbar(xp, p_means, yerr=[p_low, p_high], fmt="o", capsize=6, markersize=8, color="#1d4ed8", ecolor="#1d4ed8", linewidth=2)
    ax.set_xticks(xp, pair_labels)
    ax.set_ylabel("Paired Mean Difference (Normalized Expected Cut)")
    ax.set_title("Gate 6: Graph-Level Paired Differences with 95% Bootstrap CI (n=60)")
    p4 = out / "04_paired_differences_ci95.png"
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Success rate comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sr = [summary[m]["success_rate"] * 100.0 for m in METHODS]
    ax.bar(x, sr, color=colors, width=0.55)
    ax.set_xticks(x, labels)
    ax.set_ylabel(f"Optimum Reached Rate (%) (tol={aggregated['optimum_tolerance']:.0e})")
    ax.set_title("Gate 6: Exact-Optimum Success Rate by Method")
    p5 = out / "05_success_rate_comparison.png"
    fig.tight_layout()
    fig.savefig(p5)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Simulator evaluation-budget comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ev = [summary[m]["mean_evaluations"] for m in METHODS]
    ax.bar(x, ev, color=colors, width=0.55)
    ax.axhline(8.0, color="red", linestyle="--", linewidth=1.2, label="Max Budget = 8")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 9.5)
    ax.set_ylabel("Mean Actual Simulator Evaluations per Trial")
    ax.set_title("Gate 6: Actual Quantum Simulator Evaluation Count")
    ax.legend()
    p6 = out / "06_evaluation_budget_comparison.png"
    fig.tight_layout()
    fig.savefig(p6)
    plt.close(fig)
    saved.append(str(p6))

    # 7. Runtime and prediction-overhead comparison (stacked)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sim_ms = [summary[m]["mean_simulator_seconds"] * 1000.0 for m in METHODS]
    inf_ms = [summary[m]["mean_inference_seconds"] * 1000.0 for m in METHODS]
    ax.bar(x, sim_ms, width=0.55, label="Simulator time", color="#0ea5e9")
    ax.bar(x, inf_ms, width=0.55, bottom=sim_ms, label="ML inference overhead", color="#f97316")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean Time per Trial (ms)")
    ax.set_title("Gate 6: Simulator Runtime vs ML Inference Overhead")
    ax.legend()
    p7 = out / "07_runtime_and_overhead.png"
    fig.tight_layout()
    fig.savefig(p7)
    plt.close(fig)
    saved.append(str(p7))

    # 8. Distribution across graph instances (boxplot of graph-level means)
    gvals = aggregated["graph_level_values"]
    data = [[v[m] for v in gvals.values()] for m in METHODS]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Graph-Level Mean Best Normalized Expected Cut")
    ax.set_title("Gate 6: Distribution Across 60 Unseen Graph Instances")
    p8 = out / "08_graph_instance_distribution.png"
    fig.tight_layout()
    fig.savefig(p8)
    plt.close(fig)
    saved.append(str(p8))

    return saved
