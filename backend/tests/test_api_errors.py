"""Tests for structured errors, resource limits, extra='forbid', and CORS."""

from __future__ import annotations

from fastapi.testclient import TestClient

from graphpilot.api.main import create_app


def test_validation_limits_and_extra_fields_rejected() -> None:
    with TestClient(create_app()) as client:
        # Unknown extra field forbidden
        r_extra = client.post("/api/v1/graphs/validate", json={"nodes": [0, 1], "edges": [], "foo": "bar"})
        assert r_extra.status_code == 422
        assert r_extra.json()["error_code"] == "validation_error"

        # Graph node limit (> 12) rejected
        r_nodes = client.post("/api/v1/maxcut/exact", json={"nodes": list(range(13)), "edges": []})
        assert r_nodes.status_code == 422

        # p > 2 rejected (p=3 not implemented)
        tri = {"nodes": [0, 1, 2], "edges": [{"u": 0, "v": 1}]}
        r_p = client.post("/api/v1/qaoa/optimize", json={"graph": tri, "p": 3, "mode": "ideal"})
        assert r_p.status_code == 422

        # Shots out of range rejected
        r_shots = client.post("/api/v1/qaoa/optimize", json={"graph": tri, "p": 1, "mode": "sampled", "shots": 16})
        assert r_shots.status_code == 422

        # Unsupported custom graph family rejected for ML endpoint
        r_fam = client.post(
            "/api/v1/ml/rank-candidates",
            json={"graph": tri, "graph_family": "custom", "candidates": [{"gamma_scaled": 1.0, "beta": 0.4}]},
        )
        assert r_fam.status_code == 422

        # Candidate count > 256 rejected
        too_many = [{"gamma_scaled": 1.0, "beta": 0.5}] * 257
        r_cand = client.post(
            "/api/v1/ml/rank-candidates",
            json={"graph": tri, "graph_family": "path", "candidates": too_many},
        )
        assert r_cand.status_code == 422


def test_cors_allows_only_configured_dev_origins() -> None:
    with TestClient(create_app()) as client:
        ok = client.options(
            "/health",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
        )
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        bad = client.options(
            "/health",
            headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
        )
        assert bad.headers.get("access-control-allow-origin") is None
