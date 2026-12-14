"""Gate 10 Part H tests: Additive p=2 API schema compatibility and depth-specific ML routing."""

from __future__ import annotations

from fastapi.testclient import TestClient

from graphpilot.api.main import create_app


TRIANGLE = {
    "name": "triangle",
    "nodes": [0, 1, 2],
    "edges": [
        {"u": 0, "v": 1, "weight": 1.0},
        {"u": 1, "v": 2, "weight": 1.0},
        {"u": 0, "v": 2, "weight": 1.0},
    ],
}


def test_api_meta_and_health_expose_p2_support() -> None:
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_data = h.json()
        assert h_data["ml_ready"] is True
        assert h_data["ml_p2_ready"] is True
        assert h_data["loaded_p2_model_name"] == "extra_trees_p2"

        m = client.get("/api/v1/meta")
        assert m.status_code == 200
        assert m.json()["supported_qaoa_depths"] == [1, 2]
        assert m.json()["ml_p2_ready"] is True


def test_api_qaoa_optimize_supports_p1_and_p2() -> None:
    app = create_app()
    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/qaoa/optimize",
            json={"graph": TRIANGLE, "p": 1, "mode": "ideal", "seed": 42, "maxiter": 10},
        )
        assert r1.status_code == 200
        assert r1.json()["p"] == 1
        assert len(r1.json()["final_gammas"]) == 1
        assert len(r1.json()["final_betas"]) == 1

        r2 = client.post(
            "/api/v1/qaoa/optimize",
            json={"graph": TRIANGLE, "p": 2, "mode": "ideal", "seed": 42, "maxiter": 10},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["p"] == 2
        assert len(d2["final_gammas"]) == 2
        assert len(d2["final_betas"]) == 2
        assert d2["gate_counts"]["rzz"] == 6
        assert d2["gate_counts"]["rx"] == 6


def test_api_ml_rank_candidates_routes_p1_and_p2_and_validates_schema() -> None:
    app = create_app()
    with TestClient(app) as client:
        # p=2 valid 4D request
        r2 = client.post(
            "/api/v1/ml/rank-candidates",
            json={
                "graph": TRIANGLE,
                "graph_family": "cycle",
                "p": 2,
                "candidates": [
                    {"gamma_scaled": 1.0, "beta": 0.5, "gamma_scaled_2": 2.0, "beta_2": 0.8},
                    {"gamma_scaled": 2.5, "beta": 1.1, "gamma_scaled_2": 0.7, "beta_2": 0.3},
                ],
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["qaoa_p"] == 2
        assert d2["model_name"] == "extra_trees_p2"
        assert d2["is_prediction"] is True
        assert d2["simulator_evaluated"] is False
        assert len(d2["ranked_candidates"]) == 2
        assert d2["ranked_candidates"][0]["gamma_scaled_2"] is not None

        # p=2 missing layer 2 parameters -> 400
        r_bad = client.post(
            "/api/v1/ml/rank-candidates",
            json={
                "graph": TRIANGLE,
                "graph_family": "cycle",
                "p": 2,
                "candidates": [{"gamma_scaled": 1.0, "beta": 0.5}],
            },
        )
        assert r_bad.status_code == 400
