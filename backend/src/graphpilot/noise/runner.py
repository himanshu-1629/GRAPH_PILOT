"""Deterministic 18-graph Gate 9 noise experiment runner."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from graphpilot.data.generator import generate_graph
from graphpilot.noise.experiment import run_noise_comparison
from graphpilot.noise.models import ILLUSTRATIVE_NOISE_PROFILES
from graphpilot.qaoa.optimizer import optimize_qaoa


DEFAULT_OUT_DIR = Path("data/gate9_noise")
DEFAULT_SEEDS = (11, 22, 33)


def run_gate9_experiment_suite(
    output_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    shots: int = 2048,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Run controlled 5-condition noise comparisons on 18 deterministic graphs (3/family)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 3 graphs per family, sizes 4..8 (bounded fast CPU execution with 2048 shots)
    suite_specs = [
        ("path", [4, 5, 6]),
        ("cycle", [4, 5, 6]),
        ("erdos_renyi", [5, 6, 7]),
        ("watts_strogatz", [6, 6, 8]),
        ("barabasi_albert", [5, 6, 7]),
        ("random_regular", [4, 6, 8]),
    ]

    records: list[dict[str, Any]] = []
    jsonl_path = out / "noise_experiment_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for fam_idx, (family, sizes) in enumerate(suite_specs):
            for idx, n in enumerate(sizes):
                g_seed = 90_000 + fam_idx * 100 + idx
                kwargs: dict[str, Any] = {"weighted": (idx == 1)}
                if family == "erdos_renyi":
                    kwargs["p"] = 0.55
                elif family == "watts_strogatz":
                    kwargs["k"] = 2
                    kwargs["p"] = 0.3
                elif family == "barabasi_albert":
                    kwargs["m"] = 2
                elif family == "random_regular":
                    kwargs["d"] = 2 if n % 2 == 1 else 3

                gen = generate_graph(family, n, seed=g_seed, **kwargs)
                # Establish ONE ideal-optimized (gamma, beta) held fixed across all noise conditions
                opt = optimize_qaoa(gen.graph, p=1, mode="ideal", seed=42, maxiter=30)
                gamma = float(opt.final_gammas[0])
                beta = float(opt.final_betas[0])

                for profile_name, profile in ILLUSTRATIVE_NOISE_PROFILES.items():
                    for sim_seed in seeds:
                        comp = run_noise_comparison(
                            gen.graph,
                            gamma,
                            beta,
                            profile,
                            p=1,
                            shots=shots,
                            seed=sim_seed,
                        )
                        rec = {
                            "experiment_id": f"g9_{uuid.uuid4().hex[:12]}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                            "graph_family": family,
                            "graph_seed": g_seed,
                            "graph_config": gen.config,
                            **comp,
                        }
                        records.append(rec)
                        fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")

    # Aggregate degradation summary by profile & condition
    summary: dict[str, dict[str, Any]] = {}
    for pname in ILLUSTRATIVE_NOISE_PROFILES:
        prows = [r for r in records if r["noise_profile"]["name"] == pname]
        summary[pname] = {}
        for cond in ("ideal_sampled", "gate_noise_only", "readout_noise_only", "combined_noise"):
            norm_cuts = np.array([r["conditions"][cond]["estimated_normalized_cut"] for r in prows], dtype=float)
            degrads = np.array([r["conditions"][cond]["relative_degradation"] for r in prows], dtype=float)
            opt_probs = np.array(
                [r["conditions"][cond]["optimal_measurement_probability"] for r in prows],
                dtype=float,
            )
            summary[pname][cond] = {
                "n_runs": len(prows),
                "mean_normalized_cut": float(norm_cuts.mean()),
                "mean_relative_degradation": float(degrads.mean()),
                "mean_optimal_probability": float(opt_probs.mean()),
            }

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "n_graphs": 18,
        "graphs_per_family": 3,
        "seeds": list(seeds),
        "shots_per_condition": int(shots),
        "profiles": list(ILLUSTRATIVE_NOISE_PROFILES.keys()),
        "total_comparison_records": len(records),
        "is_hardware_result": False,
        "noise_parameters_are_illustrative": True,
        "summary_by_profile_and_condition": summary,
    }
    (out / "noise_experiment_summary.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = run_gate9_experiment_suite()
    print(json.dumps(result["summary_by_profile_and_condition"], indent=2))
