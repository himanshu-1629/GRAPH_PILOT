"""Actual QAOA optimization router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from graphpilot.api.schemas.errors import ApiErrorResponse
from graphpilot.api.schemas.qaoa import QaoaOptimizeRequest, QaoaOptimizeResponse
from graphpilot.api.services.qaoa_service import run_qaoa_optimization_service


router = APIRouter(prefix="/api/v1/qaoa", tags=["QAOA"])


@router.post(
    "/optimize",
    response_model=QaoaOptimizeResponse,
    responses={400: {"model": ApiErrorResponse}},
    summary="Run local QAOA p=1 optimization",
    description=(
        "Executes the real Qiskit/Qiskit Aer QAOA p=1 circuit and SciPy COBYLA optimizer. "
        "Distinguishes expected objective, selected bitstring cut value, and classical exact optimum."
    ),
)
def post_qaoa_optimize(req: QaoaOptimizeRequest) -> QaoaOptimizeResponse:
    try:
        return run_qaoa_optimization_service(req)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
