"""Tests for /api/v1/ml/rank-candidates and checksum failure handling."""

from __future__ import annotations

import joblib
import pytest
from fastapi.testclient import TestClient

from graphpilot.api.config import FROZEN_MODEL_PATH, FROZEN_MODEL_SHA256, ApiSettings
from graphpilot.api.main import create_app
from graphpilot.benchmark.methods import _build_candidate_feature_matrix
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.graph import builtin_graph
from graphpilot.ml.eval_ledger import ParameterCandidate


CYCLE4_PAYLOAD = {
    "nodes": [0, 1, 2, 3],
    "edges": [
        {"u": 0, "v": 1, "weight": 1.0},
        {"u": 1, "v": 2, "weight": 1.0},
        {"u": 2, "v": 3, "weight": 1.0},
        {"u": 0, "v": 3, "weight": 1.0},
    ],
    "name": "cycle4",
}


def test_ml_ranking_matches_frozen_model_and_is_descending() -> None:
    candidates_in = [
        {"candidate_id": "c0", "gamma_scaled": 0.5, "beta": 0.3},
        {"candidate_id": "c1", "gamma_scaled": 1.2, "beta": 0.4},
        {"candidate_id": "c2", "gamma_scaled": 2.4, "beta": 1.1},
    ]
    with TestClient(create_app()) as client:
        r = client.post(
            "/api/v1/ml/rank-candidates",
            json={"graph": CYCLE4_PAYLOAD, "graph_family": "cycle", "p": 1, "candidates": candidates_in},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["is_prediction"] is True
        assert data["simulator_evaluated"] is False
        assert data["model_sha256"] == FROZEN_MODEL_SHA256
        items = data["ranked_candidates"]
        scores = [item["predicted_normalized_expected_cut"] for item in items]
        assert scores == sorted(scores, reverse=True)
        assert all(item["is_prediction"] is True and item["simulator_evaluated"] is False for item in items)

        # Direct call verification against frozen model
        model = joblib.load(FROZEN_MODEL_PATH)
        desc = extract_descriptors(builtin_graph("cycle4")).to_dict()
        pcands = [
            ParameterCandidate(i, c["candidate_id"], c["gamma_scaled"], c["beta"])
            for i, c in enumerate(candidates_in)
        ]
        direct_preds = model.predict(_build_candidate_feature_matrix("cycle", desc, pcands))
        by_id = {item["candidate_id"]: item["predicted_normalized_expected_cut"] for item in items}
        assert by_id["c0"] == pytest.approx(float(direct_preds[0]), abs=1e-12)
        assert by_id["c1"] == pytest.approx(float(direct_preds[1]), abs=1e-12)
        assert by_id["c2"] == pytest.approx(float(direct_preds[2]), abs=1e-12)


def test_checksum_mismatch_disables_ml_and_returns_503() -> None:
    bad_settings = ApiSettings(expected_model_sha256="0" * 64)
    app = create_app(bad_settings)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded"
        assert h["core_ready"] is True
        assert h["ml_ready"] is False
        assert h["loaded_model_sha256"] is None

        # Non-ML core routes remain operational
        assert client.get("/api/v1/graphs/templates").status_code == 200

        # ML endpoint fails safely with 503
        r = client.post(
            "/api/v1/ml/rank-candidates",
            json={
                "graph": CYCLE4_PAYLOAD,
                "graph_family": "cycle",
                "candidates": [{"gamma_scaled": 1.0, "beta": 0.4}],
            },
        )
        assert r.status_code == 503
        assert r.json()["error_code"] == "service_unavailable"
