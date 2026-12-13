"""Typed Pydantic v2 schemas for read-only Gate 6 benchmark summary."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BenchmarkMethodSummary(BaseModel):
    method: str
    n_trials: int
    mean_best_normalized_expected_cut: float
    median_best_normalized_expected_cut: float
    mean_expected_approximation_ratio: float
    median_expected_approximation_ratio: float
    mean_normalized_optimality_gap: float
    median_normalized_optimality_gap: float
    success_rate: float
    mean_evaluations: float
    total_evaluations: int
    mean_total_seconds: float
    mean_simulator_seconds: float
    mean_inference_seconds: float


class PairedComparisonSummary(BaseModel):
    comparison: str
    n_graphs: int
    mean_diff: float
    median_diff: float
    std_diff: float
    ci95_low: float
    ci95_high: float
    wilcoxon_p_value: float | None
    wins: int
    ties: int
    losses: int


class Gate6BenchmarkSummaryResponse(BaseModel):
    read_only: bool = True
    frozen_model_name: str
    frozen_model_sha256: str
    n_unique_graphs: int
    n_weighted_graphs: int
    n_unweighted_graphs: int
    overlap_with_gate5_count: int
    trial_seeds: list[int]
    candidate_pool_size: int
    budget_per_method: int
    total_trial_method_runs: int
    summary_by_method: list[BenchmarkMethodSummary]
    paired_comparisons: list[PairedComparisonSummary]
    per_family: dict[str, dict[str, dict[str, float | int]]]
    conclusion: str = Field(
        description="Honest verified Gate 6 experimental conclusion (preserved verbatim)."
    )
