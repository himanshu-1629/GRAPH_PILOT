"""Graph and exact Max-Cut services delegating strictly to existing GraphPilot core."""

from __future__ import annotations

from graphpilot.api.schemas.graph import (
    CanonicalEdge,
    CanonicalGraphResponse,
    ExactMaxCutResponse,
    GraphDescriptorsResponse,
    GraphGenerateRequest,
    GraphInput,
    GraphRecordResponse,
    GraphTemplateListResponse,
    GraphValidateResponse,
)
from graphpilot.baselines.brute_force import MAX_BRUTE_FORCE_NODES, solve_maxcut_exact
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import generate_graph
from graphpilot.data.serialization import graph_fingerprint
from graphpilot.graph import GraphSpec, build_graph, builtin_graph
from graphpilot.maxcut import evaluate_cut


BUILTIN_TEMPLATE_NAMES = ("path3", "triangle", "cycle4", "weighted_diamond", "empty2")


def to_canonical_response(graph: GraphSpec) -> CanonicalGraphResponse:
    return CanonicalGraphResponse(
        name=graph.name,
        nodes=list(graph.nodes),
        edges=[CanonicalEdge(u=e.u, v=e.v, weight=float(e.weight)) for e in graph.edges],
        node_to_qubit={str(k): int(v) for k, v in graph.node_to_qubit.items()},
        n_nodes=graph.n_nodes,
        n_edges=graph.n_edges,
        total_weight=float(graph.total_weight),
    )


def to_descriptors_response(graph: GraphSpec) -> GraphDescriptorsResponse:
    return GraphDescriptorsResponse(**extract_descriptors(graph).to_dict())


def build_graph_from_input(payload: GraphInput) -> GraphSpec:
    edge_tuples = [(e.u, e.v, e.weight) for e in payload.edges]
    return build_graph(payload.nodes, edge_tuples, name=payload.name)


def list_templates() -> GraphTemplateListResponse:
    items: list[GraphRecordResponse] = []
    for name in BUILTIN_TEMPLATE_NAMES:
        spec = builtin_graph(name)
        items.append(
            GraphRecordResponse(
                graph_id=graph_fingerprint(spec),
                family=None,
                seed=None,
                generation_config=None,
                graph=to_canonical_response(spec),
                descriptors=to_descriptors_response(spec),
            )
        )
    return GraphTemplateListResponse(templates=items)


def generate_graph_record(req: GraphGenerateRequest) -> GraphRecordResponse:
    gen = generate_graph(
        req.family,
        req.n_nodes,
        seed=req.seed,
        p=req.p,
        k=req.k,
        m=req.m,
        d=req.d,
        weighted=req.weighted,
        weight_low=req.weight_low,
        weight_high=req.weight_high,
    )
    return GraphRecordResponse(
        graph_id=gen.graph_id,
        family=gen.family,
        seed=gen.seed,
        generation_config=dict(gen.config),
        graph=to_canonical_response(gen.graph),
        descriptors=to_descriptors_response(gen.graph),
    )


def validate_graph_input(payload: GraphInput) -> GraphValidateResponse:
    try:
        spec = build_graph_from_input(payload)
    except (ValueError, TypeError) as exc:
        return GraphValidateResponse(valid=False, errors=[str(exc)])
    return GraphValidateResponse(
        valid=True,
        graph_id=graph_fingerprint(spec),
        graph=to_canonical_response(spec),
        descriptors=to_descriptors_response(spec),
        errors=[],
    )


def solve_exact_maxcut_service(payload: GraphInput) -> ExactMaxCutResponse:
    spec = build_graph_from_input(payload)
    if spec.n_nodes > MAX_BRUTE_FORCE_NODES:
        raise ValueError(
            f"Graph has {spec.n_nodes} nodes, exceeding exact brute-force limit {MAX_BRUTE_FORCE_NODES}."
        )
    sol = solve_maxcut_exact(spec, max_nodes=MAX_BRUTE_FORCE_NODES)
    ev = evaluate_cut(spec, sol.optimal_assignment)
    return ExactMaxCutResponse(
        result_type="classical_exact_reference",
        graph_id=graph_fingerprint(spec),
        optimal_cut=float(sol.optimal_cut),
        total_weight=float(sol.total_weight),
        normalized_cut=sol.normalized_cut,
        optimal_assignment=list(sol.optimal_assignment),
        partition_a=list(sol.partition_a),
        partition_b=list(sol.partition_b),
        cut_edges=[CanonicalEdge(u=e.u, v=e.v, weight=float(e.weight)) for e in ev.cut_edges],
        num_optimal_assignments=int(sol.num_optimal_assignments),
        assignments_checked=int(sol.assignments_checked),
        elapsed_seconds=float(sol.elapsed_seconds),
    )
