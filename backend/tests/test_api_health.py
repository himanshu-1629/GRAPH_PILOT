"""Tests for /health, /api/v1/meta, lifespan, and OpenAPI schema."""

from __future__ import annotations

from fastapi.testclient import TestClient

from graphpilot.api.config import FROZEN_MODEL_SHA256
from graphpilot.api.main import create_app


def test_health_and_metadata_and_openapi() -> None:
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["core_ready"] is True
        assert body["ml_ready"] is True
        assert body["loaded_model_name"] == "extra_trees"
        assert body["loaded_model_sha256"] == FROZEN_MODEL_SHA256

        m = client.get("/api/v1/meta")
        assert m.status_code == 200
        meta = m.json()
        assert meta["supported_qaoa_depths"] == [1, 2]
        assert meta["max_api_graph_nodes"] == 12
        assert meta["max_brute_force_nodes"] == 12
        assert meta["frozen_ml_model_sha256"] == FROZEN_MODEL_SHA256
        assert "NOT a physical quantum processor" in meta["execution_note"]

        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        assert "/api/v1/ml/rank-candidates" in schema.json()["paths"]
        assert "/api/v1/qaoa/optimize" in schema.json()["paths"]
        assert client.get("/docs").status_code == 200
