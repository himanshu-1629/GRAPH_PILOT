"""Typed Pydantic v2 schemas for additive Gate 9 noise endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from graphpilot.api.schemas.common import StrictInputModel, ensure_finite
from graphpilot.api.schemas.graph import GraphInput


NoiseProfileNameLiteral = Literal["low", "moderate", "high"]


class NoiseProfileResponse(BaseModel):
    name: str
    description: str
    p_1q_depolarizing: float
    p_2q_depolarizing: float
    p_readout_bit_flip: float
    is_illustrative: bool = True
    basis_gates: list[str]
    noisy_1q_gates: list[str]
    noisy_2q_gates: list[str]
    virtual_ideal_gates: list[str]
    readout_error_convention: str


class NoiseProfilesListResponse(BaseModel):
    is_hardware_result: Literal[False] = False
    noise_parameters_are_illustrative: Literal[True] = True
    profiles: list[NoiseProfileResponse]


class CustomNoiseParams(StrictInputModel):
    p_1q_depolarizing: float = Field(ge=0.0, le=1.0)
    p_2q_depolarizing: float = Field(ge=0.0, le=1.0)
    p_readout_bit_flip: float = Field(ge=0.0, le=0.5)

    @field_validator("p_1q_depolarizing", "p_2q_depolarizing", "p_readout_bit_flip")
    @classmethod
    def _finite(cls, val: float) -> float:
        return ensure_finite(val)


class NoiseCompareRequest(StrictInputModel):
    graph: GraphInput
    p: Literal[1] = Field(default=1, description="QAOA depth (strictly p=1).")
    gamma: float = Field(description="QAOA cost parameter gamma held fixed across all 5 conditions.")
    beta: float = Field(description="QAOA mixer parameter beta held fixed across all 5 conditions.")
    profile: NoiseProfileNameLiteral = Field(default="moderate")
    custom_noise: CustomNoiseParams | None = Field(
        default=None,
        description="Optional validated custom probabilities overriding the selected profile.",
    )
    shots: int = Field(default=2048, ge=128, le=8192)
    seed: int = Field(default=42)

    @field_validator("gamma", "beta")
    @classmethod
    def _finite_param(cls, val: float) -> float:
        return ensure_finite(val)


class NoiseCompareResponse(BaseModel):
    is_hardware_result: Literal[False] = False
    noise_parameters_are_illustrative: Literal[True] = True
    simulator_mode: Literal["noisy_sampled"] = "noisy_sampled"
    graph_id: str
    graph_name: str
    n_nodes: int
    n_edges: int
    total_weight: float
    p: int
    gamma: float
    beta: float
    shots: int
    seed: int
    noise_profile: dict[str, Any]
    transpilation: dict[str, Any]
    exact_optimum_reference: float | None
    conditions: dict[str, dict[str, Any]]
    environment_versions: dict[str, str]
