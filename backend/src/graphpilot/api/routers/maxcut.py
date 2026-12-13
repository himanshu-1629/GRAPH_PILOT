"""Classical exact Max-Cut reference router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from graphpilot.api.schemas.errors import ApiErrorResponse
from graphpilot.api.schemas.graph import ExactMaxCutResponse, GraphInput
from graphpilot.api.services.graph_service import solve_exact_maxcut_service


router = APIRouter(prefix="/api/v1/maxcut", tags=["Max-Cut"])


@router.post(
    "/exact",
    response_model=ExactMaxCutResponse,
    responses={400: {"model": ApiErrorResponse}},
    summary="Exact classical Max-Cut reference solver",
    description=(
        "Computes the exact Max-Cut optimum by exhaustive brute force (max 12 nodes). "
        "This is a CLASSICAL reference solver, NOT a quantum simulation result."
    ),
)
def post_exact_maxcut(payload: GraphInput) -> ExactMaxCutResponse:
    try:
        return solve_exact_maxcut_service(payload)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
