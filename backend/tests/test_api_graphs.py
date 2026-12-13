"""Tests for /api/v1/graphs/* and /api/v1/maxcut/exact endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from graphpilot.api.main import create_app
from graphpilot.baselines.brute_force import solve_maxcut_exact
from graphpilot.data.serialization import graph_fingerprint
from graphpilot.graph import builtin_graph


def test_templates_match_core_fingerprints() -> None:
    with TestClient(create_app()) as client:
        r = client.get("/api/v1/graphs/templates")
        assert r.status_code == 200
        items = r.json()["templates"]
        names = [item["graph"]["name"] for item in items]
        assert names == ["path3", "triangle", "cycle4", "weighted_diamond", "empty2"]
        for item in items:
            spec = builtin_graph(item["graph"]["name"])
            assert item["graph_id"] == graph_fingerprint(spec)


def test_generate_reproducible_and_invalid_rejected() -> None:
    with TestClient(create_app()) as client:
        req = {"family": "erdos_renyi", "n_nodes": 6, "p": 0.5, "seed": 42, "weighted": True}
        r1 = client.post("/api/v1/graphs/generate", json=req)
        r2 = client.post("/api/v1/graphs/generate", json=req)
        assert r1.status_code == 200
        assert r1.json()["graph_id"] == r2.json()["graph_id"]

        bad = client.post("/api/v1/graphs/generate", json={"family": "watts_strogatz", "n_nodes": 6, "k": 3})
        assert bad.status_code == 400
        assert bad.json()["error_code"] == "bad_request"


def test_validate_and_exact_maxcut() -> None:
    with TestClient(create_app()) as client:
        invalid = {"nodes": [0, 1], "edges": [{"u": 0, "v": 0, "weight": 1.0}]}
        rv = client.post("/api/v1/graphs/validate", json=invalid)
        assert rv.status_code == 200
        assert rv.json()["valid"] is False
        assert rv.json()["errors"]

        tri = {"nodes": [0, 1, 2], "edges": [{"u": 0, "v": 1}, {"u": 1, "v": 2}, {"u": 0, "v": 2}]}
        re = client.post("/api/v1/maxcut/exact", json=tri)
        assert re.status_code == 200
        data = re.json()
        core_sol = solve_maxcut_exact(builtin_graph("triangle"))
        assert data["result_type"] == "classical_exact_reference"
        assert data["optimal_cut"] == core_sol.optimal_cut
        assert data["assignments_checked"] == core_sol.assignments_checked
