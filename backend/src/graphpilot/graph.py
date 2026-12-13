"""Simple undirected weighted graph representation and canonical node-to-qubit mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import networkx as nx


NodeId = int | str


@dataclass(frozen=True)
class Edge:
    """An undirected weighted edge stored with canonical node indices (u < v)."""

    u: int
    v: int
    weight: float = 1.0


@dataclass(frozen=True)
class GraphSpec:
    """Validated simple undirected graph with deterministic node-to-qubit mapping.

    Attributes:
        nodes: Sorted tuple of original node labels; index ``i`` is qubit ``i``.
        edges: Sorted tuple of canonical edges ``(u, v, weight)`` using qubit indices ``u < v``.
        name: Optional human-readable graph label.
        node_to_qubit: Immutable mapping from original node label to qubit index ``0..n-1``.
    """

    nodes: tuple[NodeId, ...]
    edges: tuple[Edge, ...]
    name: str = "unnamed"

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def total_weight(self) -> float:
        return sum(edge.weight for edge in self.edges)

    @property
    def node_to_qubit(self) -> Mapping[NodeId, int]:
        return {node: idx for idx, node in enumerate(self.nodes)}

    def qubit_to_node(self, qubit: int) -> NodeId:
        if qubit < 0 or qubit >= self.n_nodes:
            raise IndexError(f"Qubit index {qubit} out of range for graph with {self.n_nodes} nodes.")
        return self.nodes[qubit]

    def to_networkx(self) -> nx.Graph:
        """Return an equivalent NetworkX Graph using original node labels."""
        g = nx.Graph(name=self.name)
        g.add_nodes_from(self.nodes)
        for edge in self.edges:
            g.add_edge(self.nodes[edge.u], self.nodes[edge.v], weight=edge.weight)
        return g


def _sort_nodes(nodes: Iterable[NodeId]) -> tuple[NodeId, ...]:
    node_list = list(nodes)
    if not node_list:
        raise ValueError("Graph must contain at least one node.")
    if len(set(node_list)) != len(node_list):
        raise ValueError("Duplicate node labels are not allowed.")
    for node in node_list:
        if isinstance(node, bool) or not isinstance(node, (int, str)):
            raise TypeError(f"Node label must be int or str, got {type(node).__name__}: {node!r}")
    try:
        return tuple(sorted(node_list))
    except TypeError as exc:
        raise TypeError("Node labels must be mutually comparable for deterministic ordering.") from exc


def _validate_weight(weight: float, u: NodeId, v: NodeId) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"Edge ({u!r}, {v!r}) weight must be a real number, got {type(weight).__name__}.")
    w = float(weight)
    if not math.isfinite(w):
        raise ValueError(f"Edge ({u!r}, {v!r}) weight must be finite, got {weight!r}.")
    if w <= 0.0:
        raise ValueError(f"Edge ({u!r}, {v!r}) weight must be strictly positive, got {weight!r}.")
    return w


def build_graph(
    nodes: Sequence[NodeId],
    edges: Sequence[tuple[NodeId, NodeId] | tuple[NodeId, NodeId, float]],
    *,
    name: str = "unnamed",
) -> GraphSpec:
    """Validate inputs and construct a canonical :class:`GraphSpec`.

    Rejects:
    - Empty node lists or duplicate node labels.
    - Self-loops ``(u, u)``.
    - Duplicate edges, including reversed pairs ``(u, v)`` and ``(v, u)``.
    - Edges referencing unknown nodes.
    - Non-positive or non-finite edge weights (``<= 0``, ``NaN``, ``inf``).
    """
    sorted_nodes = _sort_nodes(nodes)
    index = {node: idx for idx, node in enumerate(sorted_nodes)}

    seen_pairs: set[tuple[int, int]] = set()
    canonical_edges: list[Edge] = []

    for entry in edges:
        if len(entry) == 2:
            u_raw, v_raw = entry
            w_raw: float = 1.0
        elif len(entry) == 3:
            u_raw, v_raw, w_raw = entry
        else:
            raise ValueError(f"Edge tuple must have length 2 or 3, got {entry!r}.")

        if u_raw not in index or v_raw not in index:
            raise ValueError(f"Edge ({u_raw!r}, {v_raw!r}) references a node not in graph nodes.")

        u_idx = index[u_raw]
        v_idx = index[v_raw]
        if u_idx == v_idx:
            raise ValueError(f"Self-loop ({u_raw!r}, {v_raw!r}) is not allowed.")

        weight = _validate_weight(w_raw, u_raw, v_raw)
        pair = (u_idx, v_idx) if u_idx < v_idx else (v_idx, u_idx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate edge ({u_raw!r}, {v_raw!r}) is not allowed.")
        seen_pairs.add(pair)
        canonical_edges.append(Edge(u=pair[0], v=pair[1], weight=weight))

    canonical_edges.sort(key=lambda e: (e.u, e.v))
    return GraphSpec(nodes=sorted_nodes, edges=tuple(canonical_edges), name=name)


def builtin_graph(name: str) -> GraphSpec:
    """Return a built-in tiny reference graph by name."""
    key = name.strip().lower()
    if key == "path3":
        return build_graph([0, 1, 2], [(0, 1), (1, 2)], name="path3")
    if key == "triangle":
        return build_graph([0, 1, 2], [(0, 1), (1, 2), (0, 2)], name="triangle")
    if key == "cycle4":
        return build_graph([0, 1, 2, 3], [(0, 1), (1, 2), (2, 3), (0, 3)], name="cycle4")
    if key == "weighted_diamond":
        return build_graph(
            [0, 1, 2, 3],
            [(0, 1, 2.0), (1, 2, 3.0), (2, 3, 1.0), (0, 3, 4.0), (0, 2, 5.0)],
            name="weighted_diamond",
        )
    if key == "empty2":
        return build_graph([0, 1], [], name="empty2")
    available = "path3, triangle, cycle4, weighted_diamond, empty2"
    raise ValueError(f"Unknown built-in graph {name!r}. Available: {available}.")
