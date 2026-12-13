"""Typed Pydantic v2 schemas for actual QAOA optimization."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from graphpilot.api.config import (
    MAX_OPTIMIZER_MAXITER,
    MAX_SAMPLED_SHOTS,
    MIN_OPTIMIZER_MAXITER,
    MIN_SAMPLED_SHOTS,
)
from graphpilot.api.schemas.common import SimulationModeLiteral, StrictInputModel
from graphpilot.api.schemas.graph import GraphInput, NodeIdType


class QaoaOptimizeRequest(StrictInputModel):
    graph: GraphInput
    p: Literal[1] = Field(default=1, description="QAOA depth (strictly p=1 in this version).")
    mode: SimulationModeLiteral = Field(
        default="ideal",
        description="'ideal' exact statevector expectation or 'sampled' Aer finite-shot counts.",
    )
    shots: int | None = Field(
        default=None,
        ge=MIN_SAMPLED_SHOTS,
        le=MAX_SAMPLED_SHOTS,
        description="Shot count for sampled mode (128..8192). Must be omitted/None in ideal mode.",
    )
    seed: int = Field(default=42, description="Reproducible optimizer and simulator seed.")
    maxiter: int = Field(
        default=40,
        ge=MIN_OPTIMIZER_MAXITER,
        le=MAX_OPTIMIZER_MAXITER,
        description="COBYLA iteration/evaluation budget (1..100).",
    )


class QaoaOptimizeResponse(BaseModel):
    result_type: str = Field(
        default="local_qaoa_simulation",
        description="Local CPU Qiskit/Aer simulation — NOT a physical QPU.",
    )
    graph_id: str
    p: int
    mode: SimulationModeLiteral
    shots: int | None
    seed: int | None
    optimizer_name: str
    maxiter: int
    evaluation_count: int
    optimizer_success: bool = Field(
        description="Exact termination flag reported by SciPy COBYLA (False if maxiter reached)."
    )
    optimizer_message: str
    initial_gammas: list[float]
    initial_betas: list[float]
    final_gammas: list[float]
    final_betas: list[float]
    best_expected_cut: float = Field(description="Best expected/mean cut objective from simulator.")
    total_weight: float
    normalized_expected_cut: float
    selected_bitstring: str = Field(description="Qiskit little-endian bitstring.")
    decoded_assignment: list[int] = Field(description="Canonical assignment matching sorted graph nodes.")
    partition_a: list[NodeIdType]
    partition_b: list[NodeIdType]
    actual_selected_cut_value: float = Field(description="Classical cut score of the selected bitstring.")
    exact_optimum_reference: float | None = Field(
        default=None,
        description="Classical brute-force exact optimum (reference only, NOT a quantum result).",
    )
    expected_approximation_ratio: float | None = Field(
        default=None,
        description="best_expected_cut / exact_optimum_reference.",
    )
    selected_solution_approximation_ratio: float | None = Field(
        default=None,
        description="actual_selected_cut_value / exact_optimum_reference.",
    )
    circuit_depth: int
    gate_counts: dict[str, int]
    top_distribution: dict[str, float]
    execution_duration_seconds: float
