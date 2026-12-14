"""Metadata router."""

from __future__ import annotations

from fastapi import APIRouter, Depends
import joblib
import sklearn

from graphpilot.api.config import API_VERSION, MAX_API_NODES, PROJECT_NAME
from graphpilot.api.dependencies import get_runtime_state
from graphpilot.api.lifespan import AppRuntimeState
from graphpilot.api.schemas.common import ApiMetadataResponse
from graphpilot.api.services.benchmark_service import GATE6_CONCLUSION
from graphpilot.baselines.brute_force import MAX_BRUTE_FORCE_NODES
from graphpilot.data.generator import SUPPORTED_FAMILIES
from graphpilot.data.ledger import current_environment_versions
from graphpilot.ml.eval_ledger import EVAL_SCHEMA_VERSION


router = APIRouter(prefix="/api/v1", tags=["Metadata"])


@router.get(
    "/meta",
    response_model=ApiMetadataResponse,
    summary="Verified system, package, and research metadata",
    description="Returns supported capabilities, versions, frozen model identity, and Gate 6 conclusion.",
)
def get_metadata(state: AppRuntimeState = Depends(get_runtime_state)) -> ApiMetadataResponse:
    versions = current_environment_versions()
    versions["scikit_learn"] = str(sklearn.__version__)
    versions["joblib"] = str(joblib.__version__)
    return ApiMetadataResponse(
        project_name=PROJECT_NAME,
        api_version=API_VERSION,
        execution_note="Local CPU Qiskit/Qiskit Aer simulation only — NOT a physical quantum processor (QPU).",
        algorithm_name="QAOA for Max-Cut",
        supported_qaoa_depths=[1, 2],
        available_simulation_modes=["ideal", "sampled"],
        supported_graph_families=list(SUPPORTED_FAMILIES),  # type: ignore[arg-type]
        max_api_graph_nodes=MAX_API_NODES,
        max_brute_force_nodes=MAX_BRUTE_FORCE_NODES,
        package_versions=versions,
        frozen_ml_model_name=state.model_name,
        frozen_ml_model_sha256=state.model_sha256,
        ml_feature_schema_version=EVAL_SCHEMA_VERSION,
        ml_ready=state.ml_ready,
        frozen_p2_ml_model_name=state.model_p2_name,
        frozen_p2_ml_model_sha256=state.model_p2_sha256,
        ml_p2_ready=state.ml_p2_ready,
        gate5_training_summary=state.gate5_training_summary,
        gate6_benchmark_conclusion=GATE6_CONCLUSION,
    )
