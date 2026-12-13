"""Read-only Gate 6 benchmark summary router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from graphpilot.api.dependencies import get_runtime_state
from graphpilot.api.lifespan import AppRuntimeState
from graphpilot.api.schemas.benchmark import Gate6BenchmarkSummaryResponse
from graphpilot.api.schemas.errors import ApiErrorResponse
from graphpilot.api.services.benchmark_service import load_gate6_summary


router = APIRouter(prefix="/api/v1/benchmarks", tags=["Benchmarks"])


@router.get(
    "/gate6/summary",
    response_model=Gate6BenchmarkSummaryResponse,
    responses={503: {"model": ApiErrorResponse}},
    summary="Read-only Gate 6 fair equal-budget benchmark summary",
    description="Returns the verified stored Gate 6 benchmark results and honest conclusion without modifying files or rerunning benchmarks.",
)
def get_gate6_summary(
    state: AppRuntimeState = Depends(get_runtime_state),
) -> Gate6BenchmarkSummaryResponse:
    try:
        return load_gate6_summary(state.settings.gate6_aggregated_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
