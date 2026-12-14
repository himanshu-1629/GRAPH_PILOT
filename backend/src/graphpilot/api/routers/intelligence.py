"""Frozen ML candidate-ranking router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from graphpilot.api.dependencies import get_runtime_state
from graphpilot.api.lifespan import AppRuntimeState
from graphpilot.api.schemas.errors import ApiErrorResponse
from graphpilot.api.schemas.ml import RankCandidatesRequest, RankCandidatesResponse
from graphpilot.api.services.ml_service import ModelUnavailableError, rank_candidates_service


router = APIRouter(prefix="/api/v1/ml", tags=["ML Intelligence"])


@router.post(
    "/rank-candidates",
    response_model=RankCandidatesResponse,
    responses={
        400: {"model": ApiErrorResponse},
        503: {"model": ApiErrorResponse},
    },
    summary="Rank QAOA parameter candidates using frozen ML surrogate",
    description=(
        "Predicts and ranks normalized expected cut scores using the checksum-verified frozen "
        "Gate 5 ExtraTrees model. Does NOT execute any QAOA simulation. Every response item "
        "sets is_prediction=true and simulator_evaluated=false."
    ),
)
def post_rank_candidates(
    req: RankCandidatesRequest,
    state: AppRuntimeState = Depends(get_runtime_state),
) -> RankCandidatesResponse:
    try:
        return rank_candidates_service(
            req,
            model=state.model,
            model_name=state.model_name,
            model_sha256=state.model_sha256,
            ml_diagnostic=state.ml_diagnostic,
            model_p2=state.model_p2,
            model_p2_name=state.model_p2_name,
            model_p2_sha256=state.model_p2_sha256,
            ml_p2_diagnostic=state.ml_p2_diagnostic,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
