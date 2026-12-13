"""Gate 9 tests: Aer noise models, transpilation matching, reproducibility, and API endpoints."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from graphpilot.api.main import create_app
from graphpilot.graph import builtin_graph
from graphpilot.noise.experiment import run_noise_comparison
from graphpilot.noise.models import (
    NOISE_BASIS_GATES,
    NoiseProfile,
    build_aer_noise_model,
    get_noise_profile,
)


def test_noise_profile_validation_rejects_invalid_probs() -> None:
    for bad in (-0.01, 1.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            NoiseProfile("bad", "bad", bad, 0.01, 0.01).validate()
    with pytest.raises(ValueError):
        NoiseProfile("bad_ro", "bad", 0.01, 0.01, 0.6).validate()


def test_noise_model_applies_to_transpiled_instructions_and_reproduces() -> None:
    g = builtin_graph("triangle")
    profile = get_noise_profile("moderate")
    nm = build_aer_noise_model(profile, include_gate_noise=True, include_readout_noise=True)
    assert "sx" in nm.noise_instructions
    assert "cx" in nm.noise_instructions
    assert "measure" in nm.noise_instructions

    r1 = run_noise_comparison(g, 0.7, 0.4, profile, p=1, shots=512, seed=42)
    r2 = run_noise_comparison(g, 0.7, 0.4, profile, p=1, shots=512, seed=42)

    assert r1["is_hardware_result"] is False
    assert r1["noise_parameters_are_illustrative"] is True
    assert r1["transpilation"]["basis_gates"] == list(NOISE_BASIS_GATES)

    # Verify noise instructions actually match transpiled gates
    gate_cond = r1["conditions"]["gate_noise_only"]
    assert "cx" in gate_cond["noise_instructions_matched_in_circuit"]
    assert "sx" in gate_cond["noise_instructions_matched_in_circuit"]
    ro_cond = r1["conditions"]["readout_noise_only"]
    assert "measure" in ro_cond["noise_instructions_matched_in_circuit"]

    # Fixed-seed reproducibility
    assert r1["conditions"]["combined_noise"]["counts"] == r2["conditions"]["combined_noise"]["counts"]
    assert r1["conditions"]["ideal_statevector"]["expected_cut"] == pytest.approx(
        r2["conditions"]["ideal_statevector"]["expected_cut"], abs=1e-12
    )


def test_noise_api_endpoints_and_validation() -> None:
    with TestClient(create_app()) as client:
        rp = client.get("/api/v1/noise/profiles")
        assert rp.status_code == 200
        pdata = rp.json()
        assert pdata["is_hardware_result"] is False
        assert pdata["noise_parameters_are_illustrative"] is True
        names = [p["name"] for p in pdata["profiles"]]
        assert names == ["low", "moderate", "high"]

        tri = {"nodes": [0, 1, 2], "edges": [{"u": 0, "v": 1}, {"u": 1, "v": 2}, {"u": 0, "v": 2}]}
        rc = client.post(
            "/api/v1/noise/compare",
            json={
                "graph": tri,
                "p": 1,
                "gamma": 0.7,
                "beta": 0.4,
                "profile": "high",
                "shots": 512,
                "seed": 42,
            },
        )
        assert rc.status_code == 200
        cdata = rc.json()
        assert cdata["simulator_mode"] == "noisy_sampled"
        assert cdata["is_hardware_result"] is False
        assert cdata["noise_parameters_are_illustrative"] is True
        assert set(cdata["conditions"].keys()) == {
            "ideal_statevector",
            "ideal_sampled",
            "gate_noise_only",
            "readout_noise_only",
            "combined_noise",
        }

        # Invalid custom readout probability rejected
        bad = client.post(
            "/api/v1/noise/compare",
            json={
                "graph": tri,
                "gamma": 0.7,
                "beta": 0.4,
                "custom_noise": {"p_1q_depolarizing": 0.01, "p_2q_depolarizing": 0.02, "p_readout_bit_flip": 0.9},
            },
        )
        assert bad.status_code == 422
