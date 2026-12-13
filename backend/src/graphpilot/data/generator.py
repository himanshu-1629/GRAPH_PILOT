"""Deterministic multi-family graph generator validated through GraphSpec."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import networkx as nx
import numpy as np

from graphpilot.data.serialization import graph_fingerprint
from graphpilot.graph import GraphSpec, build_graph


DEFAULT_MIN_NODES = 4
DEFAULT_MAX_NODES = 12

SUPPORTED_FAMILIES = (
    "path",
    "cycle",
    "erdos_renyi",
    "watts_strogatz",
    "barabasi_albert",
    "random_regular",
)


@dataclass(frozen=True)
class GeneratedGraph:
    """Generated graph paired with immutable generation metadata and stable graph_id."""

    graph: GraphSpec
    graph_id: str
    family: str
    seed: int
    config: dict[str, Any]


def _validate_n_nodes(n_nodes: int, *, min_nodes: int = DEFAULT_MIN_NODES, max_nodes: int = DEFAULT_MAX_NODES) -> int:
    if isinstance(n_nodes, bool) or not isinstance(n_nodes, int):
        raise ValueError(f"n_nodes must be an integer, got {n_nodes!r}.")
    if n_nodes < min_nodes or n_nodes > max_nodes:
        raise ValueError(f"n_nodes must be in [{min_nodes}, {max_nodes}], got {n_nodes}.")
    return n_nodes


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    return seed


def _validate_weight_bounds(weight_low: float, weight_high: float) -> tuple[float, float]:
    low = float(weight_low)
    high = float(weight_high)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"Weight bounds must be finite, got ({weight_low!r}, {weight_high!r}).")
    if low <= 0.0 or high <= 0.0:
        raise ValueError(f"Weight bounds must be strictly positive, got ({low}, {high}).")
    if low > high:
        raise ValueError(f"weight_low ({low}) must be <= weight_high ({high}).")
    return low, high


def generate_graph(
    family: str,
    n_nodes: int,
    *,
    seed: int = 42,
    p: float | None = None,
    k: int | None = None,
    m: int | None = None,
    d: int | None = None,
    weighted: bool = False,
    weight_low: float = 0.5,
    weight_high: float = 2.0,
    min_nodes: int = DEFAULT_MIN_NODES,
    max_nodes: int = DEFAULT_MAX_NODES,
    name: str | None = None,
) -> GeneratedGraph:
    """Deterministically generate and validate a graph from a supported family.

    Supported families:
        - ``path``: path graph on ``n_nodes`` vertices.
        - ``cycle``: cycle graph on ``n_nodes`` vertices.
        - ``erdos_renyi``: G(n, p) with probability ``p`` in ``[0, 1]`` (may be disconnected).
        - ``watts_strogatz``: small-world graph with even degree ``k`` (``2 <= k < n``) and rewiring ``p``.
        - ``barabasi_albert``: preferential-attachment graph with ``m`` (``1 <= m < n``).
        - ``random_regular``: ``d``-regular graph (``0 <= d < n`` and ``n * d`` even).

    When ``weighted=True``, positive edge weights are drawn deterministically in
    ``[weight_low, weight_high]`` using a dedicated ``numpy.random.default_rng(seed)``
    sorted over canonical ``(u, v)`` edges so NetworkX ordering never affects results.
    """
    fam = family.strip().lower()
    if fam not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported graph family {family!r}. Supported: {', '.join(SUPPORTED_FAMILIES)}.")

    n = _validate_n_nodes(n_nodes, min_nodes=min_nodes, max_nodes=max_nodes)
    s = _validate_seed(seed)
    config: dict[str, Any] = {"n_nodes": n, "weighted": bool(weighted)}

    if fam == "path":
        nx_g = nx.path_graph(n)
    elif fam == "cycle":
        if n < 3:
            raise ValueError(f"cycle graph requires n_nodes >= 3, got {n}.")
        nx_g = nx.cycle_graph(n)
    elif fam == "erdos_renyi":
        prob = 0.5 if p is None else float(p)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError(f"erdos_renyi probability p must be in [0, 1], got {p!r}.")
        config["p"] = prob
        nx_g = nx.erdos_renyi_graph(n=n, p=prob, seed=s)
    elif fam == "watts_strogatz":
        neighbors = 2 if k is None else int(k)
        prob = 0.3 if p is None else float(p)
        if neighbors < 2 or neighbors >= n or neighbors % 2 != 0:
            raise ValueError(
                f"watts_strogatz k must be an even integer with 2 <= k < n_nodes ({n}), got {k!r}."
            )
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError(f"watts_strogatz rewiring probability p must be in [0, 1], got {p!r}.")
        config["k"] = neighbors
        config["p"] = prob
        nx_g = nx.watts_strogatz_graph(n=n, k=neighbors, p=prob, seed=s)
    elif fam == "barabasi_albert":
        attach = 2 if m is None else int(m)
        if attach < 1 or attach >= n:
            raise ValueError(
                f"barabasi_albert m must satisfy 1 <= m < n_nodes ({n}), got {m!r}."
            )
        config["m"] = attach
        nx_g = nx.barabasi_albert_graph(n=n, m=attach, seed=s)
    else:  # random_regular
        degree = 2 if d is None else int(d)
        if degree < 0 or degree >= n or (n * degree) % 2 != 0:
            raise ValueError(
                f"random_regular d must satisfy 0 <= d < n_nodes ({n}) with n*d even, got {d!r}."
            )
        config["d"] = degree
        nx_g = nx.random_regular_graph(d=degree, n=n, seed=s)

    sorted_nodes = sorted(int(node) for node in nx_g.nodes())
    sorted_pairs = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in nx_g.edges())

    if weighted:
        low, high = _validate_weight_bounds(weight_low, weight_high)
        config["weight_low"] = low
        config["weight_high"] = high
        rng = np.random.default_rng(s + 1_000_003)
        edges = [
            (u, v, round(float(rng.uniform(low, high)), 6))
            for u, v in sorted_pairs
        ]
    else:
        edges = [(u, v, 1.0) for u, v in sorted_pairs]

    graph_name = name or f"{fam}_n{n}_s{s}{'_w' if weighted else ''}"
    spec = build_graph(sorted_nodes, edges, name=graph_name)
    gid = graph_fingerprint(spec)

    return GeneratedGraph(
        graph=spec,
        graph_id=gid,
        family=fam,
        seed=s,
        config=config,
    )
