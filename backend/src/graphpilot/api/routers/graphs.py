"""Graph templates, generation, and validation router."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from graphpilot.api.schemas.errors import ApiErrorResponse
from graphpilot.api.schemas.graph import (
    GraphGenerateRequest,
    GraphInput,
    GraphRecordResponse,
    GraphTemplateListResponse,
    GraphValidateResponse,
)
from graphpilot.api.services.graph_service import (
    generate_graph_record,
    list_templates,
    validate_graph_input,
)


router = APIRouter(prefix="/api/v1/graphs", tags=["Graphs"])


@router.get(
    "/templates",
    response_model=GraphTemplateListResponse,
    summary="List built-in tiny reference graphs",
    description="Returns path3, triangle, cycle4, weighted_diamond, and empty2 directly from graphpilot.graph.",
)
def get_templates() -> GraphTemplateListResponse:
    return list_templates()


@router.post(
    "/generate",
    response_model=GraphRecordResponse,
    responses={400: {"model": ApiErrorResponse}},
    summary="Deterministically generate a graph",
    description="Calls the existing Gate 4 graph generator and descriptor extractor.",
)
def post_generate_graph(req: GraphGenerateRequest) -> GraphRecordResponse:
    try:
        return generate_graph_record(req)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/validate",
    response_model=GraphValidateResponse,
    summary="Validate a user-supplied graph",
    description="Delegates strictly to graphpilot.graph.build_graph without repairing invalid inputs.",
)
def post_validate_graph(payload: GraphInput) -> GraphValidateResponse:
    return validate_graph_input(payload)
