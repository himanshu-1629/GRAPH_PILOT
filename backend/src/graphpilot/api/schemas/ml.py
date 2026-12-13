"""Typed Pydantic v2 schemas for frozen ML candidate ranking."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from graphpilot.api.config import MAX_ML_CANDIDATES
from graphpilot.api.schemas.common import GraphFamilyLiteral, StrictInputModel, ensure_finite
from graphpilot.api.schemas.graph import GraphInput


class ParameterCandidateInput(StrictInputModel):
    candidate_id: str | None = Field(default=None, max_length=64)
    gamma_scaled: float = Field(description="Scale-normalized gamma = gamma * mean_edge_weight.")
    beta: float = Field(description="QAOA mixer parameter beta.")

    @field_validator("gamma_scaled", "beta")
    @classmethod
    def _finite_param(cls, val: float) -> float:
        return ensure_finite(val)


class RankCandidatesRequest(StrictInputModel):
    graph: GraphInput
    graph_family: GraphFamilyLiteral = Field(
        description="Graph family supported by the frozen Gate 5 ExtraTrees encoder."
    )
    p: Literal[1] = Field(default=1, description="QAOA depth (strictly p=1).")
    candidates: list[ParameterCandidateInput] = Field(
        min_length=1,
        max_length=MAX_ML_CANDIDATES,
        description="Candidate parameter vectors to rank (1..256).",
    )


class RankedCandidateItem(BaseModel):
    rank: int = Field(ge=1)
    candidate_index: int = Field(ge=0)
    candidate_id: str
    gamma_scaled: float
    gamma: float
    beta: float
    predicted_normalized_expected_cut: float = Field(
        description="ML surrogate prediction — NOT an observed simulator score."
    )
    is_prediction: Literal[True] = True
    simulator_evaluated: Literal[False] = False


class RankCandidatesResponse(BaseModel):
    is_prediction: Literal[True] = True
    simulator_evaluated: Literal[False] = False
    disclaimer: str = Field(
        default="Scores are offline ML surrogate predictions only. No QAOA circuit was executed."
    )
    model_name: str
    model_sha256: str
    graph_id: str
    graph_family: GraphFamilyLiteral
    n_candidates: int
    inference_duration_seconds: float
    ranked_candidates: list[RankedCandidateItem]
