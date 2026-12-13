"""Typed Pydantic v2 schemas for graphs, descriptors, and exact Max-Cut reference."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from graphpilot.api.config import MAX_API_NODES
from graphpilot.api.schemas.common import GraphFamilyLiteral, StrictInputModel, ensure_finite


NodeIdType = int | str


class EdgeInput(StrictInputModel):
    u: NodeIdType = Field(description="First endpoint node label.")
    v: NodeIdType = Field(description="Second endpoint node label.")
    weight: float = Field(default=1.0, gt=0.0, description="Strictly positive finite edge weight.")

    @field_validator("weight")
    @classmethod
    def _finite_weight(cls, val: float) -> float:
        return ensure_finite(val, "weight")


class GraphInput(StrictInputModel):
    nodes: list[NodeIdType] = Field(min_length=1, max_length=MAX_API_NODES, description="Graph node labels.")
    edges: list[EdgeInput] = Field(default_factory=list, description="Simple undirected weighted edges.")
    name: str = Field(default="user_graph", max_length=80)


class CanonicalEdge(BaseModel):
    u: int = Field(description="Canonical qubit index u < v.")
    v: int = Field(description="Canonical qubit index v > u.")
    weight: float


class CanonicalGraphResponse(BaseModel):
    name: str
    nodes: list[NodeIdType]
    edges: list[CanonicalEdge]
    node_to_qubit: dict[str, int]
    n_nodes: int
    n_edges: int
    total_weight: float


class GraphDescriptorsResponse(BaseModel):
    n_nodes: int
    n_edges: int
    density: float
    min_degree: int
    max_degree: int
    mean_degree: float
    degree_variance: float
    n_components: int
    clustering_coefficient: float
    min_weight: float | None = None
    max_weight: float | None = None
    mean_weight: float | None = None
    std_weight: float | None = None
    total_weight: float


class GraphGenerateRequest(StrictInputModel):
    family: GraphFamilyLiteral
    n_nodes: int = Field(ge=4, le=MAX_API_NODES, description="Number of nodes (4..12).")
    seed: int = Field(default=42, description="Deterministic generation seed.")
    p: float | None = Field(default=None, ge=0.0, le=1.0, description="Edge/rewiring probability where applicable.")
    k: int | None = Field(default=None, ge=2, description="Watts-Strogatz even degree k < n_nodes.")
    m: int | None = Field(default=None, ge=1, description="Barabasi-Albert attachment count m < n_nodes.")
    d: int | None = Field(default=None, ge=0, description="Random-regular degree d < n_nodes (n*d even).")
    weighted: bool = Field(default=False)
    weight_low: float = Field(default=0.5, gt=0.0)
    weight_high: float = Field(default=2.0, gt=0.0)

    @field_validator("p", "weight_low", "weight_high")
    @classmethod
    def _finite_optional(cls, val: float | None) -> float | None:
        return None if val is None else ensure_finite(val)


class GraphRecordResponse(BaseModel):
    graph_id: str = Field(description="Canonical SHA-256 graph fingerprint.")
    family: str | None = None
    seed: int | None = None
    generation_config: dict[str, object] | None = None
    graph: CanonicalGraphResponse
    descriptors: GraphDescriptorsResponse


class GraphTemplateListResponse(BaseModel):
    templates: list[GraphRecordResponse]


class GraphValidateResponse(BaseModel):
    valid: bool
    graph_id: str | None = None
    graph: CanonicalGraphResponse | None = None
    descriptors: GraphDescriptorsResponse | None = None
    errors: list[str] = Field(default_factory=list)


class ExactMaxCutResponse(BaseModel):
    result_type: str = Field(
        default="classical_exact_reference",
        description="Explicitly labeled as a classical brute-force reference, NOT a quantum result.",
    )
    graph_id: str
    optimal_cut: float
    total_weight: float
    normalized_cut: float | None
    optimal_assignment: list[int]
    partition_a: list[NodeIdType]
    partition_b: list[NodeIdType]
    cut_edges: list[CanonicalEdge]
    num_optimal_assignments: int
    assignments_checked: int
    elapsed_seconds: float
