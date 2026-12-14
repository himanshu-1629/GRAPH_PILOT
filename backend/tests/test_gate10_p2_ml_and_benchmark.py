"""Gate 10 Parts C-G tests: 4D Sobol sampling, p=2 ML schema/splits, diversity selection, and COBYLA cap."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pytest

from graphpilot.benchmark.p2_benchmark import (
    run_p2_cobyla_capped,
    select_diversity_aware_p2,
)
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import generate_graph
from graphpilot.ml.p2_dataset import (
    P2EvaluationLedger,
    generate_sobol_p2_candidates,
)
from graphpilot.ml.p2_training import (
    P2_CATEGORICAL_FEATURES,
    P2_FEATURE_SCHEMA_VERSION,
    P2_FORBIDDEN_LEAKAGE_FIELDS,
    P2_NUMERIC_FEATURES,
    build_p2_feature_matrix,
    build_p2_graph_splits,
    load_p2_model_artifact,
)


def test_4d_sobol_reproducibility_and_bounds() -> None:
    c1 = generate_sobol_p2_candidates(32, seed=2026)
    c2 = generate_sobol_p2_candidates(32, seed=2026)
    assert c1 == c2
    assert len(c1) == 32
    for c in c1:
        assert 0.0 <= c.gamma_scaled_1 <= 2.0 * math.pi
        assert 0.0 <= c.beta_1 <= math.pi
        assert 0.0 <= c.gamma_scaled_2 <= 2.0 * math.pi
        assert 0.0 <= c.beta_2 <= math.pi


def test_p2_dataset_validation_and_graph_splits() -> None:
    ledger = P2EvaluationLedger("data/qaoa_p2_parameter_evaluations.jsonl")
    records = ledger.read_all()
    assert len(records) == 7680
    unique_gids = {r.graph_id for r in records}
    assert len(unique_gids) == 60

    splits = build_p2_graph_splits(records, seed=42)
    assert len(splits["train"]) == 36
    assert len(splits["val"]) == 12
    assert len(splits["test"]) == 12
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])


def test_p2_feature_schema_leakage_guard_and_artifact_loading(tmp_path: Path) -> None:
    ledger = P2EvaluationLedger("data/qaoa_p2_parameter_evaluations.jsonl")
    records = ledger.read_all()[:10]
    X, fams, y, gids = build_p2_feature_matrix(records)
    assert X.shape == (10, len(P2_NUMERIC_FEATURES) + len(P2_CATEGORICAL_FEATURES))
    assert len(fams) == 10
    assert len(y) == 10
    assert len(gids) == 10

    for forbidden in ("graph_id", "exact_optimum", "expected_cut", "gamma_1", "gamma_2"):
        assert forbidden in P2_FORBIDDEN_LEAKAGE_FIELDS
        with pytest.raises(ValueError, match="Leakage"):
            build_p2_feature_matrix(records, feature_names=[forbidden])

    # Load frozen p=2 Extra Trees artifact and verify prediction works
    artifact = load_p2_model_artifact("data/ml_p2_artifacts/models/extra_trees_p2.joblib")
    assert artifact["qaoa_p"] == 2
    assert artifact["feature_schema_version"] == P2_FEATURE_SCHEMA_VERSION
    preds = artifact["pipeline"].predict(X)
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))

    # Loading a p=1 or mismatched artifact must fail cleanly
    bad_path = tmp_path / "wrong_p1.joblib"
    joblib.dump({"qaoa_p": 1, "feature_schema_version": "1.0.0", "pipeline": artifact["pipeline"]}, bad_path)
    with pytest.raises(ValueError, match="Model depth mismatch"):
        load_p2_model_artifact(bad_path)


def test_diversity_aware_selection_spreads_4d_candidates() -> None:
    cands = generate_sobol_p2_candidates(64, seed=99)
    # Give near-identical top scores to a tight cluster around candidate 0..10
    preds = np.linspace(0.9, 0.1, num=64)
    selected = select_diversity_aware_p2(cands, preds, budget=16, shortlist_size=32, diversity_weight=0.35)
    assert len(selected) == 16
    assert len(set(selected)) == 16
    assert selected[0] == 0  # Starts with highest-predicted candidate
    # Diversity selection should NOT just pick indices 0..15
    assert selected != list(range(16))


def test_cobyla_hard_evaluation_cap_enforced() -> None:
    gen = generate_graph("cycle", n_nodes=6, seed=777, weighted=True)
    desc = extract_descriptors(gen.graph).to_dict()
    res = run_p2_cobyla_capped(gen, desc, seed=101, budget=16)
    assert res["n_evaluations"] <= 16
    assert res["n_evaluations"] >= 1
    assert math.isfinite(res["best_observed_normalized_expected_cut"])
