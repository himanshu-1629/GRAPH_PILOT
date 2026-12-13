"""Runner & CLI for Gate 6 fair equal-budget benchmark."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import joblib

from graphpilot.benchmark.analysis import OPTIMUM_TOL, aggregate_benchmark_results
from graphpilot.benchmark.methods import (
    BENCHMARK_BUDGET,
    CANDIDATE_POOL_SIZE,
    run_cobyla_budgeted,
    run_ml_guided_topk,
    run_random_topk,
)
from graphpilot.benchmark.plots import generate_benchmark_plots
from graphpilot.benchmark.suite import build_gate6_benchmark_suite, load_gate5_graph_ids
from graphpilot.data.ledger import current_environment_versions
from graphpilot.ml.eval_ledger import generate_sobol_candidates


DEFAULT_GATE5_SPLITS = Path("data/graph_splits.json")
DEFAULT_GATE5_REPORT = Path("data/ml_artifacts/evaluation_report.json")
DEFAULT_MODEL_PATH = Path("data/ml_artifacts/models/extra_trees.joblib")
DEFAULT_OUT_DIR = Path("data/gate6_benchmark")
DEFAULT_TRIAL_SEEDS = (101, 202, 303)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_gate6_benchmark(
    *,
    gate5_splits_path: str | Path = DEFAULT_GATE5_SPLITS,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    output_dir: str | Path = DEFAULT_OUT_DIR,
    graphs_per_family: int = 10,
    trial_seeds: tuple[int, ...] = DEFAULT_TRIAL_SEEDS,
    candidate_pool_size: int = CANDIDATE_POOL_SIZE,
    budget: int = BENCHMARK_BUDGET,
    graph_seed_base: int = 20_000,
) -> dict[str, Any]:
    """Execute the complete frozen-model paired equal-budget Gate 6 benchmark."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_file = Path(model_path)
    model_checksum = sha256_file(model_file)
    model = joblib.load(model_file)

    gate5_ids = load_gate5_graph_ids(gate5_splits_path)
    entries, suite_manifest = build_gate6_benchmark_suite(
        gate5_ids,
        graphs_per_family=graphs_per_family,
        seed_base=graph_seed_base,
        manifest_path=out / "benchmark_graph_manifest.json",
    )

    candidate_pools = {
        seed: generate_sobol_candidates(candidate_pool_size, seed=seed)
        for seed in trial_seeds
    }
    pool_manifest = {
        "pool_size": int(candidate_pool_size),
        "budget_per_method": int(budget),
        "trial_seeds": list(trial_seeds),
        "sampling_method": "sobol_scrambled",
        "gamma_scaled_domain": [0.0, 6.283185307179586],
        "beta_domain": [0.0, 3.141592653589793],
    }
    (out / "candidate_pool_manifest.json").write_text(
        json.dumps(pool_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    raw_trials_path = out / "raw_trial_results.jsonl"
    trial_rows: list[dict[str, Any]] = []

    with raw_trials_path.open("w", encoding="utf-8") as fh:
        for entry in entries:
            gen = entry.generated
            exact_opt = float(entry.exact.optimal_cut)
            exact_norm = float(entry.exact.normalized_cut) if entry.exact.normalized_cut is not None else 0.0

            for trial_idx, seed in enumerate(trial_seeds):
                pool = candidate_pools[seed]
                # Deterministic paired seeds for random selection and COBYLA init
                rand_seed = seed * 100_000 + gen.seed
                cobyla_seed = seed * 100_000 + gen.seed + 50_000

                res_ml = run_ml_guided_topk(gen, entry.descriptors, pool, model, budget=budget)
                res_rnd = run_random_topk(gen, entry.descriptors, pool, selection_seed=rand_seed, budget=budget)
                res_cob = run_cobyla_budgeted(gen, entry.descriptors, init_seed=cobyla_seed, budget=budget)

                for res in (res_ml, res_rnd, res_cob):
                    best_cut = float(res["best_observed_expected_cut"])
                    best_norm = float(res["best_observed_normalized_expected_cut"])
                    approx_ratio = best_cut / exact_opt if exact_opt > 0 else 0.0
                    opt_gap = max(0.0, exact_norm - best_norm)
                    reached = opt_gap <= OPTIMUM_TOL

                    row = {
                        "graph_id": gen.graph_id,
                        "graph_family": gen.family,
                        "graph_seed": int(gen.seed),
                        "n_nodes": int(gen.graph.n_nodes),
                        "weighted": bool(gen.config.get("weighted", False)),
                        "trial_index": trial_idx,
                        "trial_seed": int(seed),
                        "method": res["method"],
                        "n_evaluations": int(res["n_evaluations"]),
                        "exact_optimum": exact_opt,
                        "exact_normalized_optimum": exact_norm,
                        "best_observed_expected_cut": best_cut,
                        "best_observed_normalized_expected_cut": best_norm,
                        "expected_approximation_ratio": float(approx_ratio),
                        "normalized_optimality_gap": float(opt_gap),
                        "reached_optimum": bool(reached),
                        "inference_seconds": float(res["inference_seconds"]),
                        "selection_seconds": float(res["selection_seconds"]),
                        "simulator_seconds": float(res["simulator_seconds"]),
                        "total_seconds": float(res["total_seconds"]),
                        "evaluations": res["evaluations"],
                    }
                    trial_rows.append(row)
                    fh.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")

    aggregated = aggregate_benchmark_results(trial_rows, bootstrap_seed=42)
    plot_paths = generate_benchmark_plots(aggregated, trial_rows, out / "plots")

    env = current_environment_versions()
    import joblib as _joblib
    import matplotlib as _matplotlib
    import sklearn as _sklearn
    env["scikit_learn"] = str(_sklearn.__version__)
    env["joblib"] = str(_joblib.__version__)
    env["matplotlib"] = str(_matplotlib.__version__)

    final_report = {
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "frozen_model": {
            "path": str(model_file),
            "sha256": model_checksum,
            "model_name": "extra_trees",
        },
        "suite_summary": {
            "n_unique_graphs": suite_manifest["n_unique_graphs"],
            "n_weighted_graphs": suite_manifest["n_weighted_graphs"],
            "n_unweighted_graphs": suite_manifest["n_unweighted_graphs"],
            "overlap_with_gate5_count": suite_manifest["overlap_with_gate5_count"],
            "family_counts": suite_manifest["family_counts"],
            "n_exclusions": len(suite_manifest["exclusions"]),
        },
        "trial_config": {
            "trial_seeds": list(trial_seeds),
            "candidate_pool_size": int(candidate_pool_size),
            "budget_per_method": int(budget),
            "total_trial_method_runs": len(trial_rows),
        },
        "results": aggregated,
        "plots": plot_paths,
        "environment_versions": env,
    }
    report_path = out / "aggregated_results.json"
    report_path.write_text(json.dumps(final_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return final_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m graphpilot.benchmark.runner",
        description="GraphPilot Gate 6 — Fair Equal-Budget Benchmark Runner",
    )
    parser.add_argument("--graphs-per-family", type=int, default=10)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--gate5-splits", default=str(DEFAULT_GATE5_SPLITS))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = run_gate6_benchmark(
        gate5_splits_path=args.gate5_splits,
        model_path=args.model_path,
        output_dir=args.output_dir,
        graphs_per_family=args.graphs_per_family,
    )
    print("=== GraphPilot Gate 6 — Fair Equal-Budget Benchmark Summary ===")
    print(f"Frozen model SHA-256: {report['frozen_model']['sha256']}")
    print(f"Fresh graphs: {report['suite_summary']['n_unique_graphs']} (overlap with Gate 5 = {report['suite_summary']['overlap_with_gate5_count']})")
    print()
    for m, s in report["results"]["summary_by_method"].items():
        print(
            f"  {m:16s} | mean_norm_cut={s['mean_best_normalized_expected_cut']:.4f} | "
            f"median={s['median_best_normalized_expected_cut']:.4f} | "
            f"gap={s['mean_normalized_optimality_gap']:.4f} | "
            f"success={s['success_rate']:.2%} | evals={s['mean_evaluations']:.2f} "
            f"(total={s['total_evaluations']}) | sim={s['mean_simulator_seconds']*1000:.2f}ms | "
            f"inf={s['mean_inference_seconds']*1000:.2f}ms"
        )
    print()
    print("--- Paired Graph-Level Comparisons (95% Bootstrap CI, n=60) ---")
    for label, c in report["results"]["paired_graph_level_comparisons"].items():
        p_str = "N/A" if c["wilcoxon_p_value"] is None else f"{c['wilcoxon_p_value']:.3e}"
        print(
            f"  {label:20s} | mean_diff={c['mean_diff']:+.5f} | "
            f"CI95=[{c['ci95_low']:+.5f}, {c['ci95_high']:+.5f}] | "
            f"W/T/L={c['wins']}/{c['ties']}/{c['losses']} | Wilcoxon p={p_str}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
