"""Tests for read-only /api/v1/benchmarks/gate6/summary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from graphpilot.api.main import create_app


GATE6_PATH = Path("data/gate6_benchmark/aggregated_results.json")


def test_gate6_summary_matches_stored_file_and_is_read_only() -> None:
    before_sha = hashlib.sha256(GATE6_PATH.read_bytes()).hexdigest()
    raw = json.loads(GATE6_PATH.read_text(encoding="utf-8"))

    with TestClient(create_app()) as client:
        r = client.get("/api/v1/benchmarks/gate6/summary")
        assert r.status_code == 200
        data = r.json()
        assert data["read_only"] is True
        assert data["n_unique_graphs"] == raw["suite_summary"]["n_unique_graphs"] == 60
        assert data["overlap_with_gate5_count"] == 0
        assert "did NOT show a statistically reliable overall improvement" in data["conclusion"]
        assert "weighted cycle" in data["conclusion"]

    after_sha = hashlib.sha256(GATE6_PATH.read_bytes()).hexdigest()
    assert before_sha == after_sha
