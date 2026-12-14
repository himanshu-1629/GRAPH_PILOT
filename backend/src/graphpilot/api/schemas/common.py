"""Shared Pydantic v2 response types and validation helpers."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


SimulationModeLiteral = Literal["ideal", "sampled"]
GraphFamilyLiteral = Literal[
    "path",
    "cycle",
    "erdos_renyi",
    "watts_strogatz",
    "barabasi_albert",
    "random_regular",
]


def ensure_finite(value: float, field_name: str = "value") -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite real number.")
    return float(value)


class StrictInputModel(BaseModel):
    """Base class for all user request models: forbids extra fields."""

    model_config = ConfigDict(extra="forbid")


class ApiHealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(description="Overall service status.")
    api_version: str
    core_ready: bool = Field(description="Whether the quantum/classical core is ready.")
    ml_ready: bool = Field(description="Whether the frozen ML model passed SHA-256 verification and loaded.")
    loaded_model_name: str | None = None
    loaded_model_sha256: str | None = None
    ml_diagnostic: str | None = Field(
        default=None,
        description="Safe diagnostic message if ML readiness is False (no stack traces or paths).",
    )
    ml_p2_ready: bool = False
    loaded_p2_model_name: str | None = None
    loaded_p2_model_sha256: str | None = None
    ml_p2_diagnostic: str | None = None


class ApiMetadataResponse(BaseModel):
    project_name: str
    api_version: str
    execution_note: str = Field(
        description="Explicit distinction between local CPU simulation and physical quantum hardware."
    )
    algorithm_name: str
    supported_qaoa_depths: list[int]
    available_simulation_modes: list[SimulationModeLiteral]
    supported_graph_families: list[GraphFamilyLiteral]
    max_api_graph_nodes: int
    max_brute_force_nodes: int
    package_versions: dict[str, str]
    frozen_ml_model_name: str | None
    frozen_ml_model_sha256: str | None = None
    ml_feature_schema_version: str
    ml_ready: bool
    frozen_p2_ml_model_name: str | None = None
    frozen_p2_ml_model_sha256: str | None = None
    ml_p2_ready: bool = False
    gate5_training_summary: dict[str, object] | None = None
    gate6_benchmark_conclusion: str
