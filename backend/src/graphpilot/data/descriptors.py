"""Pure structural graph descriptor extraction (separate from generator metadata)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import networkx as nx
import numpy as np

from graphpilot.graph import GraphSpec


@dataclass(frozen=True)
class GraphDescriptors:
    """Structural descriptors for a simple undirected weighted graph.

    Undefined values on edge-less graphs (``n_edges == 0``):
        - ``min_weight``, ``max_weight``, ``mean_weight``, ``std_weight`` are ``None``.
        - ``total_weight`` is ``0.0``.
    Conventions:
        - ``degree_variance`` is the population variance (``ddof=0``) of node degrees.
        - ``std_weight`` is the population standard deviation (``ddof=0``) of edge weights.
        - ``clustering_coefficient`` is the unweighted NetworkX ``average_clustering``
          (``0.0`` when ``n_nodes < 3`` or no node has degree >= 2).
        - ``density`` is ``2 * m / (n * (n - 1))`` (``0.0`` when ``n <= 1``).
    """

    n_nodes: int
    n_edges: int
    density: float
    min_degree: int
    max_degree: int
    mean_degree: float
    degree_variance: float
    n_components: int
    clustering_coefficient: float
    min_weight: float | None
    max_weight: float | None
    mean_weight: float | None
    std_weight: float | None
    total_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_descriptors(graph: GraphSpec) -> GraphDescriptors:
    """Extract deterministic structural descriptors from a validated :class:`GraphSpec`."""
    n = graph.n_nodes
    m = graph.n_edges

    degrees = np.zeros(n, dtype=float)
    for edge in graph.edges:
        degrees[edge.u] += 1.0
        degrees[edge.v] += 1.0

    density = (2.0 * m) / (n * (n - 1)) if n > 1 else 0.0
    min_deg = int(degrees.min())
    max_deg = int(degrees.max())
    mean_deg = float(degrees.mean())
    deg_var = float(degrees.var(ddof=0))

    nx_g = graph.to_networkx()
    n_components = int(nx.number_connected_components(nx_g))
    clustering = float(nx.average_clustering(nx_g)) if n >= 3 else 0.0

    total_weight = float(graph.total_weight)
    if m > 0:
        weights = np.array([edge.weight for edge in graph.edges], dtype=float)
        min_w: float | None = float(weights.min())
        max_w: float | None = float(weights.max())
        mean_w: float | None = float(weights.mean())
        std_w: float | None = float(weights.std(ddof=0))
    else:
        min_w = None
        max_w = None
        mean_w = None
        std_w = None

    for field_name, val in (
        ("density", density),
        ("mean_degree", mean_deg),
        ("degree_variance", deg_var),
        ("clustering_coefficient", clustering),
        ("total_weight", total_weight),
        ("min_weight", min_w),
        ("max_weight", max_w),
        ("mean_weight", mean_w),
        ("std_weight", std_w),
    ):
        if val is not None and not math.isfinite(val):
            raise ValueError(f"Non-finite descriptor {field_name}: {val!r}")

    return GraphDescriptors(
        n_nodes=n,
        n_edges=m,
        density=density,
        min_degree=min_deg,
        max_degree=max_deg,
        mean_degree=mean_deg,
        degree_variance=deg_var,
        n_components=n_components,
        clustering_coefficient=clustering,
        min_weight=min_w,
        max_weight=max_w,
        mean_weight=mean_w,
        std_weight=std_w,
        total_weight=total_weight,
    )
