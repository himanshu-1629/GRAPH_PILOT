"""Surrogate model training, regression & per-graph ranking evaluation, and artifact saving."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from graphpilot.data.ledger import current_environment_versions
from graphpilot.ml.eval_ledger import ParameterEvaluationRecord
from graphpilot.ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_FIELD,
    build_feature_matrix,
)
from graphpilot.ml.splits import GraphSplitManifest, partition_records_by_split


def _to_object_array(x_num: np.ndarray, families: Sequence[str]) -> np.ndarray:
    """Combine numeric matrix and categorical family strings for ColumnTransformer."""
    n = x_num.shape[0]
    arr = np.empty((n, x_num.shape[1] + 1), dtype=object)
    arr[:, : x_num.shape[1]] = x_num
    arr[:, x_num.shape[1]] = list(families)
    return arr


def _make_preprocessor(n_numeric: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(range(n_numeric))),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n_numeric]),
        ]
    )


def build_model_specs(seed: int = 42) -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    """Return reproducible scikit-learn pipelines and explicit hyperparameter dictionaries."""
    n_num = len(NUMERIC_FEATURES)
    specs: dict[str, tuple[Pipeline, dict[str, Any]]] = {
        "dummy_mean": (
            Pipeline([
                ("prep", _make_preprocessor(n_num)),
                ("reg", DummyRegressor(strategy="mean")),
            ]),
            {"strategy": "mean"},
        ),
        "random_forest": (
            Pipeline([
                ("prep", _make_preprocessor(n_num)),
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
            {
                "n_estimators": 200,
                "max_depth": None,
                "min_samples_leaf": 2,
                "random_state": int(seed),
            },
        ),
        "extra_trees": (
            Pipeline([
                ("prep", _make_preprocessor(n_num)),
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
            {
                "n_estimators": 200,
                "max_depth": None,
                "min_samples_leaf": 2,
                "random_state": int(seed),
            },
        ),
    }
    return specs


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    graph_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute overall regression metrics and per-graph top-k selection/ranking metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.std(y_true) > 0 else None

    overall_spearman: float | None = None
    if len(y_true) >= 2 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        rho = spearmanr(y_true, y_pred).statistic
        overall_spearman = float(rho) if math.isfinite(float(rho)) else None

    by_graph: dict[str, list[tuple[float, float]]] = {}
    for gid, yt, yp in zip(graph_ids, y_true, y_pred):
        by_graph.setdefault(gid, []).append((float(yt), float(yp)))

    top1_regrets: list[float] = []
    top5_regrets: list[float] = []
    best_in_top1 = 0
    best_in_top5 = 0
    per_graph_rhos: list[float] = []

    for gid, pairs in sorted(by_graph.items()):
        true_vals = np.array([p[0] for p in pairs], dtype=float)
        pred_vals = np.array([p[1] for p in pairs], dtype=float)
        best_true = float(true_vals.max())

        # Deterministic tie-breaking by index via stable argsort
        order = np.argsort(-pred_vals, kind="mergesort")
        top1_true = float(true_vals[order[0]])
        k5 = min(5, len(order))
        top5_true = float(true_vals[order[:k5]].max())

        top1_regrets.append(best_true - top1_true)
        top5_regrets.append(best_true - top5_true)
        if math.isclose(top1_true, best_true, abs_tol=1e-9):
            best_in_top1 += 1
        if math.isclose(top5_true, best_true, abs_tol=1e-9):
            best_in_top5 += 1

        if len(true_vals) >= 2 and np.std(true_vals) > 0 and np.std(pred_vals) > 0:
            rho = spearmanr(true_vals, pred_vals).statistic
            if math.isfinite(float(rho)):
                per_graph_rhos.append(float(rho))

    n_graphs = len(by_graph)
    return {
        "n_rows": int(len(y_true)),
        "n_graphs": n_graphs,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman_overall": overall_spearman,
        "mean_per_graph_spearman": float(np.mean(per_graph_rhos)) if per_graph_rhos else None,
        "top1_regret_mean": float(np.mean(top1_regrets)),
        "top5_regret_mean": float(np.mean(top5_regrets)),
        "best_in_top1_rate": float(best_in_top1 / n_graphs) if n_graphs else None,
        "best_in_top5_rate": float(best_in_top5 / n_graphs) if n_graphs else None,
    }


def train_and_evaluate(
    records: Sequence[ParameterEvaluationRecord],
    split_manifest: GraphSplitManifest,
    output_dir: str | Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Train all three models on train split, select by validation RMSE, evaluate test once."""
    split_manifest.verify_disjoint()
    train_recs, val_recs, test_recs = partition_records_by_split(records, split_manifest)

    x_tr_num, f_tr, y_tr, g_tr = build_feature_matrix(train_recs)
    x_va_num, f_va, y_va, g_va = build_feature_matrix(val_recs)
    x_te_num, f_te, y_te, g_te = build_feature_matrix(test_recs)

    X_tr = _to_object_array(x_tr_num, f_tr)
    X_va = _to_object_array(x_va_num, f_va)
    X_te = _to_object_array(x_te_num, f_te)

    out_path = Path(output_dir)
    models_dir = out_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    specs = build_model_specs(seed=seed)
    val_metrics: dict[str, dict[str, Any]] = {}
    hyperparams: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}
    model_paths: dict[str, str] = {}

    for name, (pipeline, params) in specs.items():
        pipeline.fit(X_tr, y_tr)
        val_pred = pipeline.predict(X_va)
        val_metrics[name] = evaluate_predictions(y_va, val_pred, g_va)
        hyperparams[name] = params
        fitted_models[name] = pipeline

        artifact_path = models_dir / f"{name}.joblib"
        joblib.dump(pipeline, artifact_path)
        model_paths[name] = str(artifact_path)

    # Select best model strictly on validation RMSE (never peeking at test set)
    selected_model_name = min(val_metrics.keys(), key=lambda m: val_metrics[m]["rmse"])

    # Evaluate all models once on test set for transparent reporting
    test_metrics: dict[str, dict[str, Any]] = {}
    for name, pipeline in fitted_models.items():
        test_pred = pipeline.predict(X_te)
        test_metrics[name] = evaluate_predictions(y_te, test_pred, g_te)

    env = current_environment_versions()
    import joblib as _joblib
    import sklearn as _sklearn
    env["scikit_learn"] = str(_sklearn.__version__)
    env["joblib"] = str(_joblib.__version__)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": int(seed),
        "target_field": TARGET_FIELD,
        "feature_schema": {
            "numeric_features": list(NUMERIC_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
        },
        "split_counts": {
            "train_graphs": len(split_manifest.train_graph_ids),
            "val_graphs": len(split_manifest.val_graph_ids),
            "test_graphs": len(split_manifest.test_graph_ids),
            "train_rows": len(train_recs),
            "val_rows": len(val_recs),
            "test_rows": len(test_recs),
        },
        "selection_criterion": "lowest validation RMSE",
        "selected_model": selected_model_name,
        "hyperparameters": hyperparams,
        "model_artifacts": model_paths,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "environment_versions": env,
    }
    report_path = out_path / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
