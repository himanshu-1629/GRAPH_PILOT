"""Typed result dataclasses for QAOA simulation and optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from graphpilot.maxcut import CutEvaluation


SimulationMode = Literal["ideal", "sampled"]


@dataclass(frozen=True)
class SimulationResult:
    """Result from a single QAOA evaluation on a local simulator.

    Clearly distinguishes ``ideal`` exact statevector expectation from ``sampled``
    finite-shot Aer execution.
    """

    mode: SimulationMode
    p: int
    gammas: tuple[float, ...]
    betas: tuple[float, ...]
    shots: int | None
    seed: int | None
    expected_cut: float
    total_weight: float
    normalized_expected_cut: float | None
    distribution: dict[str, float]
    counts: dict[str, int] | None
    best_bitstring: str
    best_cut_eval: CutEvaluation
    circuit_depth: int
    gate_counts: dict[str, int]
    elapsed_seconds: float
    qiskit_version: str
    qiskit_aer_version: str


@dataclass(frozen=True)
class OptimizationTracePoint:
    """One objective evaluation recorded during classical optimization."""

    eval_index: int
    gammas: tuple[float, ...]
    betas: tuple[float, ...]
    expected_cut: float
    normalized_expected_cut: float | None
    elapsed_seconds: float


@dataclass(frozen=True)
class OptimizationResult:
    """Result from classical optimization of QAOA parameters."""

    graph_name: str
    mode: SimulationMode
    p: int
    optimizer_name: str
    seed: int | None
    shots: int | None
    maxiter: int
    initial_gammas: tuple[float, ...]
    initial_betas: tuple[float, ...]
    final_gammas: tuple[float, ...]
    final_betas: tuple[float, ...]
    final_simulation: SimulationResult
    best_trace_point: OptimizationTracePoint
    trace: tuple[OptimizationTracePoint, ...]
    n_evaluations: int
    success: bool
    message: str
    elapsed_seconds: float
    approximation_ratio_expected: float | None = None
    approximation_ratio_best_bitstring: float | None = None
