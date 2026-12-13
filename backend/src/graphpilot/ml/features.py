"""Leakage-free feature engineering and dataset validation for Gate 5."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from graphpilot.data.serialization import graph_from_canonical
from graphpilot.ml.eval_ledger import ParameterEvaluationRecord


DESCRIPTOR_FEATURES = (
    "n_nodes",
    "n_edges",
    "density",
    "min_degree",
    "max_degree",
    "mean_degree",
    "degree_variance",
    "n_components",
    "clustering_coefficient",
    "min_weight",
    "max_weight",
    "mean_weight",
    "std_weight",
    "total_weight",
)

CANDIDATE_FEATURES = (
    "gamma_scaled",
    "beta",
    "qaoa_p",
)

NUMERIC_FEATURES = DESCRIPTOR_FEATURES + CANDIDATE_FEATURES
CATEGORICAL_FEATURES = ("graph_family",)
TARGET_FIELD = "simulated_normalized_expected_cut"

FORBIDDEN_LEAKAGE_FIELDS = frozenset(
    {
        "evaluation_id",
        "graph_id",
        "graph_seed",
        "sampling_seed",
        "canonical_graph",
        "expected_cut",
        "simulated_normalized_expected_cut",
        "actual_cut_value",
        "selected_bitstring",
        "partition_a",
        "partition_b",
        "exact_optimum",
        "approximation_ratio",
        "expected_approximation_ratio",
        "selected_solution_approximation_ratio",
        "execution_duration_seconds",
        "timestamp_utc",
        "candidate_id",
        "gamma",
    }
)


def validate_dataset_records(
    records: Sequence[ParameterEvaluationRecord],
    *,
    expected_candidates_per_graph: int | None = None,
) -> dict[str, Any]:
    """Validate dataset integrity and return a concise summary dictionary."""
    if not records:
        raise ValueError("Dataset contains zero evaluation records.")

    seen_eval_ids: set[str] = set()
    by_graph: dict[str, list[ParameterEvaluationRecord]] = {}

    for rec in records:
        if rec.evaluation_id in seen_eval_ids:
            raise ValueError(f"Duplicate evaluation_id detected: {rec.evaluation_id}")
        seen_eval_ids.add(rec.evaluation_id)

        if rec.status != "completed":
            raise ValueError(f"Non-completed record in training dataset: {rec.evaluation_id} ({rec.status})")
        if rec.simulator_mode != "ideal" or rec.qaoa_p != 1:
            raise ValueError(f"Unexpected mode/p in record {rec.evaluation_id}: {rec.simulator_mode}, p={rec.qaoa_p}")

        for feat in DESCRIPTOR_FEATURES:
            if feat not in rec.graph_descriptors or rec.graph_descriptors[feat] is None:
                raise ValueError(f"Missing or None descriptor '{feat}' in record {rec.evaluation_id}")
            val = float(rec.graph_descriptors[feat])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite descriptor '{feat}' in record {rec.evaluation_id}: {val}")

        if rec.total_weight <= 0.0:
            raise ValueError(f"Edge-less graph record forbidden in training dataset: {rec.evaluation_id}")

        target = float(rec.simulated_normalized_expected_cut)
        if not math.isfinite(target) or target < -1e-9 or target > 1.0 + 1e-9:
            raise ValueError(f"Invalid target in record {rec.evaluation_id}: {target}")

        expected_ratio = float(rec.expected_cut) / float(rec.total_weight)
        if not math.isclose(target, expected_ratio, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Target mismatch in {rec.evaluation_id}: stored={target}, computed={expected_ratio}"
            )

        # Ensure canonical graph reconstructs cleanly
        rebuilt = graph_from_canonical(rec.canonical_graph)
        if rebuilt.n_edges == 0:
            raise ValueError(f"Reconstructed graph has no edges for {rec.evaluation_id}")

        by_graph.setdefault(rec.graph_id, []).append(rec)

    candidate_counts = {gid: len(rows) for gid, rows in by_graph.items()}
    if expected_candidates_per_graph is not None:
        bad = {gid: cnt for gid, cnt in candidate_counts.items() if cnt != expected_candidates_per_graph}
        if bad:
            raise ValueError(
                f"Graphs with unexpected candidate count (expected {expected_candidates_per_graph}): {bad}"
            )

    return {
        "n_records": len(records),
        "n_unique_graphs": len(by_graph),
        "min_candidates_per_graph": min(candidate_counts.values()),
        "max_candidates_per_graph": max(candidate_counts.values()),
        "valid": True,
    }


def extract_feature_row(record: ParameterEvaluationRecord) -> dict[str, Any]:
    """Extract strictly pre-evaluation features for one parameter record."""
    row: dict[str, Any] = {}
    for feat in DESCRIPTOR_FEATURES:
        row[feat] = float(record.graph_descriptors[feat])
    row["gamma_scaled"] = float(record.gamma_scaled)
    row["beta"] = float(record.beta)
    row["qaoa_p"] = float(record.qaoa_p)
    row["graph_family"] = str(record.graph_family)

    overlap = FORBIDDEN_LEAKAGE_FIELDS.intersection(row.keys())
    if overlap:
        raise RuntimeError(f"Leakage fields accidentally included in features: {overlap}")
    return row


def build_feature_matrix(
    records: Sequence[ParameterEvaluationRecord],
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Return ``(X_numeric, families, y, graph_ids)`` with zero leakage fields."""
    n = len(records)
    x_num = np.zeros((n, len(NUMERIC_FEATURES)), dtype=float)
    families: list[str] = []
    y = np.zeros(n, dtype=float)
    graph_ids: list[str] = []

    for i, rec in enumerate(records):
        row = extract_feature_row(rec)
        for j, feat in enumerate(NUMERIC_FEATURES):
            x_num[i, j] = row[feat]
        families.append(row["graph_family"])
        y[i] = float(rec.simulated_normalized_expected_cut)
        graph_ids.append(rec.graph_id)

    return x_num, families, y, graph_ids
