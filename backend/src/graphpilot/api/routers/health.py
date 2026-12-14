"""Health & readiness router."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from graphpilot.api.config import API_VERSION
from graphpilot.api.dependencies import get_runtime_state
from graphpilot.api.lifespan import AppRuntimeState
from graphpilot.api.schemas.common import ApiHealthResponse


router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=ApiHealthResponse,
    summary="Service health and readiness check",
    description="Reports core readiness and verified frozen ML model availability separately.",
)
def health_check(state: AppRuntimeState = Depends(get_runtime_state)) -> ApiHealthResponse:
    overall = "ok" if state.ml_ready else "degraded"
    return ApiHealthResponse(
        status=overall,
        api_version=API_VERSION,
        core_ready=True,
        ml_ready=state.ml_ready,
        loaded_model_name=state.model_name,
        loaded_model_sha256=state.model_sha256,
        ml_diagnostic=state.ml_diagnostic,
        ml_p2_ready=state.ml_p2_ready,
        loaded_p2_model_name=state.model_p2_name,
        loaded_p2_model_sha256=state.model_p2_sha256,
        ml_p2_diagnostic=state.ml_p2_diagnostic,
    )
