"""Canonical JSON serialization and stable SHA-256 fingerprinting for GraphSpec."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from graphpilot.graph import GraphSpec, build_graph


def canonical_graph_dict(graph: GraphSpec) -> dict[str, Any]:
    """Serialize a :class:`GraphSpec` into a deterministic canonical dictionary.

    Nodes are already sorted in ``graph.nodes`` (defining qubit index ``0..n-1``).
    Edges are sorted by ``(u, v)`` with ``u < v``. Weights are stored as Python floats
    rounded to exact IEEE-754 representation via JSON ``sort_keys=True``.
    """
    return {
        "nodes": list(graph.nodes),
        "edges": [
            {"u": int(e.u), "v": int(e.v), "weight": float(e.weight)}
            for e in sorted(graph.edges, key=lambda edge: (edge.u, edge.v))
        ],
    }


def graph_fingerprint(graph: GraphSpec) -> str:
    """Compute a stable SHA-256 fingerprint from the canonical graph structure.

    Independent of ``graph.name`` or NetworkX construction/insertion order.
    """
    payload = json.dumps(canonical_graph_dict(graph), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def graph_from_canonical(data: dict[str, Any], *, name: str = "reconstructed") -> GraphSpec:
    """Reconstruct and validate a :class:`GraphSpec` from a canonical graph dictionary."""
    if not isinstance(data, dict):
        raise ValueError(f"Canonical graph must be a dict, got {type(data).__name__}.")
    if "nodes" not in data or "edges" not in data:
        raise ValueError("Canonical graph dictionary must contain 'nodes' and 'edges'.")

    nodes = data["nodes"]
    raw_edges = data["edges"]
    if not isinstance(nodes, list) or not isinstance(raw_edges, list):
        raise ValueError("Canonical graph 'nodes' and 'edges' must be lists.")

    edge_tuples: list[tuple[int | str, int | str, float]] = []
    for entry in raw_edges:
        if not isinstance(entry, dict) or not {"u", "v", "weight"}.issubset(entry.keys()):
            raise ValueError(f"Malformed canonical edge entry: {entry!r}")
        u_idx = int(entry["u"])
        v_idx = int(entry["v"])
        if u_idx < 0 or u_idx >= len(nodes) or v_idx < 0 or v_idx >= len(nodes):
            raise ValueError(f"Canonical edge index out of range: {entry!r}")
        edge_tuples.append((nodes[u_idx], nodes[v_idx], float(entry["weight"])))

    return build_graph(nodes, edge_tuples, name=name)
