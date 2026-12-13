"""Additive Gate 9 noise simulation router (does not modify /api/v1/qaoa/optimize)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from graphpilot.api.schemas.errors import ApiErrorResponse
from graphpilot.api.schemas.noise import (
    NoiseCompareRequest,
    NoiseCompareResponse,
    NoiseProfileResponse,
    NoiseProfilesListResponse,
)
from graphpilot.api.services.graph_service import build_graph_from_input
from graphpilot.noise.experiment import run_noise_comparison
from graphpilot.noise.models import (
    ILLUSTRATIVE_NOISE_PROFILES,
    NoiseProfile,
    get_noise_profile,
)


router = APIRouter(prefix="/api/v1/noise", tags=["Noise Simulation"])


@router.get(
    "/profiles",
    response_model=NoiseProfilesListResponse,
    summary="List illustrative Qiskit Aer noise profiles",
    description="Returns illustrative local simulation noise profiles (NOT physical QPU calibrations).",
)
def list_noise_profiles() -> NoiseProfilesListResponse:
    return NoiseProfilesListResponse(
        profiles=[NoiseProfileResponse(**p.to_dict()) for p in ILLUSTRATIVE_NOISE_PROFILES.values()]
    )


@router.post(
    "/compare",
    response_model=NoiseCompareResponse,
    responses={400: {"model": ApiErrorResponse}},
    summary="Compare ideal, gate-noisy, readout-noisy, and combined-noise QAOA",
    description=(
        "Evaluates the exact same graph and (gamma, beta) parameters across 5 controlled conditions: "
        "ideal_statevector, ideal_sampled, gate_noise_only, readout_noise_only, and combined_noise. "
        "All noise is simulated locally in Qiskit Aer — NOT physical quantum hardware."
    ),
)
def post_noise_compare(req: NoiseCompareRequest) -> NoiseCompareResponse:
    try:
        spec = build_graph_from_input(req.graph)
        if req.custom_noise is not None:
            profile = NoiseProfile(
                name="custom",
                description="User-supplied illustrative noise probabilities (NOT physical QPU calibration).",
                p_1q_depolarizing=req.custom_noise.p_1q_depolarizing,
                p_2q_depolarizing=req.custom_noise.p_2q_depolarizing,
                p_readout_bit_flip=req.custom_noise.p_readout_bit_flip,
            )
        else:
            profile = get_noise_profile(req.profile)
        result = run_noise_comparison(
            spec,
            req.gamma,
            req.beta,
            profile,
            p=req.p,
            shots=req.shots,
            seed=req.seed,
        )
        return NoiseCompareResponse(**result)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
