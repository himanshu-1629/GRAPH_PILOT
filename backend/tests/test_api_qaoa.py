"""Tests for /api/v1/qaoa/optimize (ideal and sampled modes)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from graphpilot.api.main import create_app
from graphpilot.graph import builtin_graph
from graphpilot.maxcut import evaluate_qiskit_bitstring


TRIANGLE_PAYLOAD = {
    "nodes": [0, 1, 2],
    "edges": [{"u": 0, "v": 1}, {"u": 1, "v": 2}, {"u": 0, "v": 2}],
    "name": "triangle",
}


def test_qaoa_ideal_reproducible_and_bitstring_consistent() -> None:
    with TestClient(create_app()) as client:
        req = {"graph": TRIANGLE_PAYLOAD, "p": 1, "mode": "ideal", "seed": 42, "maxiter": 20}
        r1 = client.post("/api/v1/qaoa/optimize", json=req)
        r2 = client.post("/api/v1/qaoa/optimize", json=req)
        assert r1.status_code == 200
        d1, d2 = r1.json(), r2.json()
        assert d1["mode"] == "ideal"
        assert d1["shots"] is None
        assert d1["best_expected_cut"] == pytest.approx(d2["best_expected_cut"])
        assert d1["final_gammas"] == pytest.approx(d2["final_gammas"])

        ev = evaluate_qiskit_bitstring(builtin_graph("triangle"), d1["selected_bitstring"])
        assert d1["decoded_assignment"] == list(ev.assignment)
        assert d1["partition_a"] == list(ev.partition_a)
        assert d1["partition_b"] == list(ev.partition_b)
        assert d1["actual_selected_cut_value"] == pytest.approx(ev.cut_value)
        assert d1["expected_approximation_ratio"] == pytest.approx(
            d1["best_expected_cut"] / d1["exact_optimum_reference"]
        )
        assert d1["selected_solution_approximation_ratio"] == pytest.approx(
            d1["actual_selected_cut_value"] / d1["exact_optimum_reference"]
        )


def test_qaoa_sampled_respects_shots_and_seed() -> None:
    with TestClient(create_app()) as client:
        req = {"graph": TRIANGLE_PAYLOAD, "p": 1, "mode": "sampled", "shots": 256, "seed": 42, "maxiter": 10}
        r = client.post("/api/v1/qaoa/optimize", json=req)
        assert r.status_code == 200
        d = r.json()
        assert d["mode"] == "sampled"
        assert d["shots"] == 256
        assert 1 <= d["evaluation_count"] <= 15
        assert sum(d["top_distribution"].values()) == pytest.approx(1.0)
