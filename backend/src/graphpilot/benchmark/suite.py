"""Fresh Gate 6 benchmark graph suite with zero overlap against ALL Gate 5 graphs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from graphpilot.baselines.brute_force import ExactSolution, solve_maxcut_exact
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import GeneratedGraph, generate_graph
from graphpilot.data.serialization import canonical_graph_dict


@dataclass(frozen=True)
class BenchmarkGraphEntry:
    """One fresh benchmark graph paired with its post-hoc exact optimum reference."""

    generated: GeneratedGraph
    exact: ExactSolution
    descriptors: dict[str, Any]


def load_gate5_graph_ids(splits_path: str | Path) -> set[str]:
    """Load the union of ALL Gate 5 graph IDs (train, validation, and test)."""
    data = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    return (
        set(data["train_graph_ids"])
        | set(data["val_graph_ids"])
        | set(data["test_graph_ids"])
    )


def build_gate6_benchmark_suite(
    gate5_graph_ids: set[str],
    *,
    graphs_per_family: int = 10,
    seed_base: int = 20_000,
    manifest_path: str | Path | None = None,
) -> tuple[list[BenchmarkGraphEntry], dict[str, Any]]:
    """Generate 60 fresh benchmark graphs guaranteed disjoint from ``gate5_graph_ids``.

    Wait: note that small unweighted ``path`` and ``cycle`` graphs on ``n`` nodes are
    unique up to canonical node ordering. To guarantee 10 distinct non-overlapping graphs
    per family while keeping node sizes in ``4..12``, ``path`` and ``cycle`` use distinct
    weighted realizations whenever an unweighted canonical graph already exists in Gate 5.
    Every exclusion is logged explicitly.
    """
    entries: list[BenchmarkGraphEntry] = []
    exclusions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    families_specs: list[tuple[str, list[tuple[int, dict[str, Any]]]]] = [
        (
            "path",
            [(n, {"weighted": True, "weight_low": 0.4, "weight_high": 3.0}) for n in [4, 5, 6, 7, 8, 9, 10, 11, 12, 6]],
        ),
        (
            "cycle",
            [(n, {"weighted": True, "weight_low": 0.4, "weight_high": 3.0}) for n in [4, 5, 6, 7, 8, 9, 10, 11, 12, 8]],
        ),
        (
            "erdos_renyi",
            [(n, {"p": 0.4 if i % 3 == 0 else (0.55 if i % 3 == 1 else 0.7), "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 9])],
        ),
        (
            "watts_strogatz",
            [(n, {"k": 2 if n <= 6 else 4, "p": 0.2 if i % 2 == 0 else 0.45, "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 10])],
        ),
        (
            "barabasi_albert",
            [(n, {"m": 1 if n <= 5 else 2, "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 7])],
        ),
        (
            "random_regular",
            [(n, {"d": 2 if n % 2 == 1 else (3 if i % 2 == 1 else 2), "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 10])],
        ),
    ]

    for fam_idx, (family, spec_list) in enumerate(families_specs):
        count = 0
        attempt = 0
        while count < graphs_per_family and attempt < graphs_per_family * 50:
            n_nodes, raw_kwargs = spec_list[count % len(spec_list)]
            seed = seed_base + fam_idx * 1000 + attempt
            attempt += 1
            gen = generate_graph(family, n_nodes, seed=seed, **raw_kwargs)
            if gen.graph.n_edges == 0:
                exclusions.append({"family": family, "seed": seed, "graph_id": gen.graph_id, "reason": "no_edges"})
                continue
            if gen.graph_id in gate5_graph_ids:
                exclusions.append({"family": family, "seed": seed, "graph_id": gen.graph_id, "reason": "overlap_with_gate5"})
                continue
            if gen.graph_id in seen_ids:
                exclusions.append({"family": family, "seed": seed, "graph_id": gen.graph_id, "reason": "duplicate_in_gate6"})
                continue
            seen_ids.add(gen.graph_id)
            exact = solve_maxcut_exact(gen.graph)
            desc = extract_descriptors(gen.graph).to_dict()
            entries.append(BenchmarkGraphEntry(generated=gen, exact=exact, descriptors=desc))
            count += 1

        if count < graphs_per_family:
            raise RuntimeError(f"Could only generate {count}/{graphs_per_family} unique fresh graphs for family '{family}'.")

    # Double-check zero overlap with Gate 5
    gate6_ids = {e.generated.graph_id for e in entries}
    overlap = gate6_ids & gate5_graph_ids
    if overlap:
        raise RuntimeError(f"FATAL: Gate 6 graph overlap with Gate 5 detected: {overlap}")

    family_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    weighted_count = 0
    for e in entries:
        family_counts[e.generated.family] = family_counts.get(e.generated.family, 0) + 1
        key = str(e.generated.graph.n_nodes)
        node_counts[key] = node_counts.get(key, 0) + 1
        if e.generated.config.get("weighted", False):
            weighted_count += 1

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed_base": int(seed_base),
        "n_unique_graphs": len(entries),
        "n_weighted_graphs": weighted_count,
        "n_unweighted_graphs": len(entries) - weighted_count,
        "overlap_with_gate5_count": len(overlap),
        "family_counts": dict(sorted(family_counts.items())),
        "node_size_distribution": dict(sorted(node_counts.items(), key=lambda kv: int(kv[0]))),
        "exclusions": exclusions,
        "graphs": [
            {
                "graph_id": e.generated.graph_id,
                "family": e.generated.family,
                "seed": e.generated.seed,
                "config": e.generated.config,
                "canonical_graph": canonical_graph_dict(e.generated.graph),
                "descriptors": e.descriptors,
                "exact_optimum_reference_only": float(e.exact.optimal_cut),
                "exact_normalized_optimum_reference_only": e.exact.normalized_cut,
            }
            for e in entries
        ],
    }

    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return entries, manifest
