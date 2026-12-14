"""Gate 10 Part E: Leakage-free p=2 feature engineering, graph-grouped splits, and model training."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from graphpilot.data.ledger import current_environment_versions
from graphpilot.ml.features import DESCRIPTOR_FEATURES, FORBIDDEN_LEAKAGE_FIELDS
from graphpilot.ml.p2_dataset import P2EvaluationRecord
from graphpilot.ml.training import evaluate_predictions


P2_FEATURE_SCHEMA_VERSION = "2.0.0"

P2_CANDIDATE_FEATURES = (
    "gamma_scaled_1",
    "beta_1",
    "gamma_scaled_2",
    "beta_2",
)

P2_NUMERIC_FEATURES = DESCRIPTOR_FEATURES + P2_CANDIDATE_FEATURES
P2_CATEGORICAL_FEATURES = ("graph_family",)
P2_TARGET_FIELD = "simulated_normalized_expected_cut"

P2_FORBIDDEN_LEAKAGE_FIELDS = FORBIDDEN_LEAKAGE_FIELDS | frozenset({"gamma_1", "gamma_2"})


def build_p2_feature_matrix(
    records: Sequence[P2EvaluationRecord],
    *,
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Build leakage-free p=2 feature matrix (18 numeric + 1 categorical graph_family)."""
    selected = tuple(feature_names) if feature_names is not None else (P2_NUMERIC_FEATURES + P2_CATEGORICAL_FEATURES)
    bad = [f for f in selected if f in P2_FORBIDDEN_LEAKAGE_FIELDS]
    if bad:
        raise ValueError(f"Leakage detected: forbidden fields in p=2 model features: {bad}")
    unknown = [f for f in selected if f not in P2_NUMERIC_FEATURES and f not in P2_CATEGORICAL_FEATURES]
    if unknown:
        raise ValueError(f"Unknown p=2 model feature names: {unknown}")

    n = len(records)
    n_num = len(P2_NUMERIC_FEATURES)
    arr = np.empty((n, n_num + 1), dtype=object)
    y = np.empty(n, dtype=float)
    graph_ids: list[str] = []

    for i, rec in enumerate(records):
        for j, feat in enumerate(DESCRIPTOR_FEATURES):
            arr[i, j] = float(rec.graph_descriptors[feat])
        arr[i, len(DESCRIPTOR_FEATURES)] = float(rec.gamma_scaled_1)
        arr[i, len(DESCRIPTOR_FEATURES) + 1] = float(rec.beta_1)
        arr[i, len(DESCRIPTOR_FEATURES) + 2] = float(rec.gamma_scaled_2)
        arr[i, len(DESCRIPTOR_FEATURES) + 3] = float(rec.beta_2)
        arr[i, n_num] = str(rec.graph_family)
        y[i] = float(rec.simulated_normalized_expected_cut)
        graph_ids.append(rec.graph_id)

    return arr, [rec.graph_family for rec in records], y, graph_ids


def build_p2_candidate_feature_matrix(
    graph_family: str,
    descriptors: dict[str, Any],
    candidates: Sequence[Any],
) -> np.ndarray:
    """Build exact p=2 feature matrix from pre-simulation descriptors and 4D candidates."""
    n_num = len(P2_NUMERIC_FEATURES)
    arr = np.empty((len(candidates), n_num + 1), dtype=object)
    desc_vals = [float(descriptors[feat]) for feat in DESCRIPTOR_FEATURES]
    offset = len(DESCRIPTOR_FEATURES)
    for i, cand in enumerate(candidates):
        arr[i, :offset] = desc_vals
        arr[i, offset] = float(cand.gamma_scaled_1)
        arr[i, offset + 1] = float(cand.beta_1)
        arr[i, offset + 2] = float(cand.gamma_scaled_2)
        arr[i, offset + 3] = float(cand.beta_2)
        arr[i, n_num] = str(graph_family)
    return arr


def build_p2_graph_splits(
    records: Sequence[P2EvaluationRecord],
    *,
    seed: int = 42,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> dict[str, list[str]]:
    """Create deterministic graph_id-grouped splits stratified by graph_family (60/20/20)."""
    by_family: dict[str, list[str]] = {}
    seen: set[str] = set()
    for rec in records:
        if rec.graph_id not in seen:
            seen.add(rec.graph_id)
            by_family.setdefault(rec.graph_family, []).append(rec.graph_id)

    rng = np.random.default_rng(int(seed))
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for family in sorted(by_family):
        gids = sorted(by_family[family])
        perm = [gids[i] for i in rng.permutation(len(gids))]
        n_total = len(perm)
        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio)))
        if n_train + n_val >= n_total:
            n_val = max(1, n_total - n_train - 1)
        train_ids.extend(perm[:n_train])
        val_ids.extend(perm[n_train : n_train + n_val])
        test_ids.extend(perm[n_train + n_val :])

    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    return {
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
    }


def _make_p2_preprocessor(n_numeric: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(range(n_numeric))),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n_numeric]),
        ]
    )


def build_p2_model_specs(seed: int = 42) -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    """Reproducible scikit-learn pipelines for p=2 surrogate regression."""
    n_num = len(P2_NUMERIC_FEATURES)
    return {
        "dummy_mean": (
            Pipeline([
                ("prep", _make_p2_preprocessor(n_num)),
                ("reg", DummyRegressor(strategy="mean")),
            ]),
            {"strategy": "mean"},
        ),
        "random_forest": (
            Pipeline([
                ("prep", _make_p2_preprocessor(n_num)),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=None,
                        min_samples_leaf=2,
                        random_state=int(seed),
                        n_jobs=-1,
                    ),
                ),
            ]),
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "random_state": int(seed)},
        ),
        "extra_trees": (
            Pipeline([
                ("prep", _make_p2_preprocessor(n_num)),
                (
                    "reg",
                    ExtraTreesRegressor(
                        n_estimators=200,
                        max_depth=None,
                        min_samples_leaf=2,
                        random_state=int(seed),
                        n_jobs=-1,
                    ),
                ),
            ]),
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "random_state": int(seed)},
        ),
    }


def load_p2_model_artifact(path: str | Path) -> dict[str, Any]:
    """Load a saved p=2 model artifact and enforce depth + feature schema compatibility."""
    artifact = joblib.load(Path(path))
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError("Invalid p=2 model artifact structure: missing 'pipeline'.")
    if artifact.get("qaoa_p") != 2:
        raise ValueError(f"Model depth mismatch: expected qaoa_p=2, got {artifact.get('qaoa_p')!r}.")
    if artifact.get("feature_schema_version") != P2_FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Feature schema mismatch: expected {P2_FEATURE_SCHEMA_VERSION!r}, "
            f"got {artifact.get('feature_schema_version')!r}."
        )
    if tuple(artifact.get("numeric_features", ())) != P2_NUMERIC_FEATURES:
        raise ValueError("Numeric feature list mismatch in p=2 model artifact.")
    return artifact


def train_and_evaluate_p2_models(
    records: Sequence[P2EvaluationRecord],
    *,
    output_dir: str | Path = Path("data/ml_p2_artifacts"),
    seed: int = 42,
) -> dict[str, Any]:
    """Train Dummy, RandomForest, ExtraTrees on p=2 dataset with strict graph-grouped splits."""
    out_root = Path(output_dir)
    models_dir = out_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    splits = build_p2_graph_splits(records, seed=seed)
    split_lookup = {gid: name for name, gids in splits.items() for gid in gids}
    split_records: dict[str, list[P2EvaluationRecord]] = {"train": [], "val": [], "test": []}
    for rec in records:
        split_records[split_lookup[rec.graph_id]].append(rec)

    X_train, _, y_train, _ = build_p2_feature_matrix(split_records["train"])
    X_val, _, y_val, gids_val = build_p2_feature_matrix(split_records["val"])
    X_test, _, y_test, gids_test = build_p2_feature_matrix(split_records["test"])

    specs = build_p2_model_specs(seed=seed)
    env_versions = current_environment_versions()
    results: dict[str, Any] = {}
    val_rmses: dict[str, float] = {}

    for name, (pipeline, hyperparams) in specs.items():
        pipeline.fit(X_train, y_train)
        val_pred = np.asarray(pipeline.predict(X_val), dtype=float)
        test_pred = np.asarray(pipeline.predict(X_test), dtype=float)

        val_metrics = evaluate_predictions(y_val, val_pred, gids_val)
        test_metrics = evaluate_predictions(y_test, test_pred, gids_test)
        val_rmses[name] = float(val_metrics["rmse"])

        artifact_path = models_dir / f"{name}_p2.joblib"
        artifact_payload = {
            "model_name": name,
            "qaoa_p": 2,
            "feature_schema_version": P2_FEATURE_SCHEMA_VERSION,
            "numeric_features": list(P2_NUMERIC_FEATURES),
            "categorical_features": list(P2_CATEGORICAL_FEATURES),
            "target": P2_TARGET_FIELD,
            "hyperparameters": hyperparams,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment_versions": env_versions,
            "pipeline": pipeline,
        }
        joblib.dump(artifact_payload, artifact_path)
        sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

        results[name] = {
            "artifact_path": str(artifact_path),
            "artifact_sha256": sha256,
            "hyperparameters": hyperparams,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }

    # Select best model on validation RMSE only
    selected_name = min((m for m in results if m != "dummy_mean"), key=lambda m: val_rmses[m])
    splits_payload = {
        "seed": int(seed),
        "counts": {k: len(v) for k, v in splits.items()},
        "row_counts": {k: len(v) for k, v in split_records.items()},
        "splits": splits,
    }
    (out_root / "graph_splits.json").write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")

    report = {
        "schema_version": P2_FEATURE_SCHEMA_VERSION,
        "qaoa_p": 2,
        "seed": int(seed),
        "n_total_records": len(records),
        "split_graph_counts": splits_payload["counts"],
        "split_row_counts": splits_payload["row_counts"],
        "selected_model_by_val_rmse": selected_name,
        "models": results,
    }
    (out_root / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
