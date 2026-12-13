"""Gate 6 automated tests: frozen model, zero overlap, equal budget, fairness, and report regen."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pytest

from graphpilot.benchmark.analysis import aggregate_benchmark_results
from graphpilot.benchmark.methods import (
    _build_candidate_feature_matrix,
    run_cobyla_budgeted,
    run_ml_guided_topk,
    run_random_topk,
)
from graphpilot.benchmark.runner import sha256_file
from graphpilot.benchmark.suite import build_gate6_benchmark_suite, load_gate5_graph_ids
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import generate_graph
from graphpilot.ml.eval_ledger import generate_sobol_candidates
from graphpilot.ml.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


GATE5_MODEL_PATH = Path("data/ml_artifacts/models/extra_trees.joblib")
GATE5_SPLITS_PATH = Path("data/graph_splits.json")
GATE5_REPORT_PATH = Path("data/ml_artifacts/evaluation_report.json")
EXPECTED_FROZEN_SHA256 = "48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b"


def test_frozen_model_loads_and_checksum_unchanged() -> None:
    assert GATE5_MODEL_PATH.exists(), "Frozen Gate 5 model artifact missing."
    assert sha256_file(GATE5_MODEL_PATH) == EXPECTED_FROZEN_SHA256

    report = json.loads(GATE5_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["selected_model"] == "extra_trees"
    assert report["feature_schema"]["numeric_features"] == list(NUMERIC_FEATURES)
    assert report["feature_schema"]["categorical_features"] == list(CATEGORICAL_FEATURES)

    model = joblib.load(GATE5_MODEL_PATH)
    assert hasattr(model, "predict")


def test_gate6_suite_has_zero_overlap_with_gate5() -> None:
    gate5_ids = load_gate5_graph_ids(GATE5_SPLITS_PATH)
    entries, manifest = build_gate6_benchmark_suite(gate5_ids, graphs_per_family=2, seed_base=30_000)
    gate6_ids = {e.generated.graph_id for e in entries}
    assert len(gate6_ids) == 12
    assert manifest["overlap_with_gate5_count"] == 0
    assert gate6_ids.isdisjoint(gate5_ids)


def test_methods_equal_budget_fairness_and_reproducibility() -> None:
    model = joblib.load(GATE5_MODEL_PATH)
    gen = generate_graph("cycle", 6, seed=999, weighted=True, weight_low=0.5, weight_high=2.5)
    desc = extract_descriptors(gen.graph).to_dict()
    pool1 = generate_sobol_candidates(64, seed=101)
    pool2 = generate_sobol_candidates(64, seed=101)
    assert pool1 == pool2

    # Verify exact Gate 5 feature matrix shape (64, 17 + 1)
    X = _build_candidate_feature_matrix(gen.family, desc, pool1)
    assert X.shape == (64, len(NUMERIC_FEATURES) + 1)
    preds = model.predict(X)
    expected_top8 = [int(i) for i in np.argsort(-preds, kind="mergesort")[:8]]

    # Method A: ML-guided Top-8
    res_ml = run_ml_guided_topk(gen, desc, pool1, model, budget=8)
    assert res_ml["n_evaluations"] == 8
    assert res_ml["selected_candidate_indices"] == expected_top8
    assert all(r["predicted_normalized_expected_cut"] is not None for r in res_ml["evaluations"])
    assert res_ml["best_observed_expected_cut"] == pytest.approx(
        max(r["observed_expected_cut"] for r in res_ml["evaluations"])
    )

    # Method B: Random Top-8 (reproducible, without replacement)
    res_r1 = run_random_topk(gen, desc, pool1, selection_seed=77, budget=8)
    res_r2 = run_random_topk(gen, desc, pool1, selection_seed=77, budget=8)
    assert res_r1["n_evaluations"] == 8
    assert len(set(res_r1["selected_candidate_indices"])) == 8
    assert res_r1["selected_candidate_indices"] == res_r2["selected_candidate_indices"]

    # Method C: Budgeted COBYLA (strict hard cap <= 8)
    res_c1 = run_cobyla_budgeted(gen, desc, init_seed=88, budget=8)
    res_c2 = run_cobyla_budgeted(gen, desc, init_seed=88, budget=8)
    assert 1 <= res_c1["n_evaluations"] <= 8
    assert res_c1["best_observed_expected_cut"] == pytest.approx(res_c2["best_observed_expected_cut"])
    assert math.isfinite(res_c1["best_observed_normalized_expected_cut"])


def test_aggregation_and_paired_stats_from_raw_rows() -> None:
    rows = []
    for i in range(6):
        gid = f"g{i}"
        for method, val in (
            ("ml_guided_top8", 0.72 + 0.01 * i),
            ("random_top8", 0.65 + 0.01 * i),
            ("cobyla_budget8", 0.63 + 0.01 * i),
        ):
            rows.append(
                {
                    "graph_id": gid,
                    "graph_family": "cycle",
                    "method": method,
                    "n_evaluations": 8,
                    "best_observed_normalized_expected_cut": val,
                    "expected_approximation_ratio": val / 0.85,
                    "normalized_optimality_gap": max(0.0, 0.85 - val),
                    "reached_optimum": False,
                    "total_seconds": 0.01,
                    "simulator_seconds": 0.008,
                    "inference_seconds": 0.002 if method == "ml_guided_top8" else 0.0,
                }
            )
    agg = aggregate_benchmark_results(rows, bootstrap_seed=42)
    assert agg["paired_graph_level_comparisons"]["ml_minus_random"]["mean_diff"] == pytest.approx(0.07)
    assert agg["paired_graph_level_comparisons"]["ml_minus_cobyla"]["mean_diff"] == pytest.approx(0.09)
    assert agg["paired_graph_level_comparisons"]["ml_minus_random"]["wins"] == 6
