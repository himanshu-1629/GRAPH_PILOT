"""QAOA circuit construction for Max-Cut using the documented sign convention.

Mathematical convention:
    Objective (maximize):
        C(x) = sum_{(u,v) in E} w_{uv} * 1[x_u != x_v]

    Cost operator:
        C_hat = (1/2) * sum_{(u,v) in E} w_{uv} * (I - Z_u Z_v)

    Mixer operator:
        B_hat = sum_{u in V} X_u

    Layers (p >= 1):
        Initial state: H^{otimes n} |0>^{otimes n}
        Cost separator: U_C(gamma) = exp(-i * gamma * C_hat)
            Implemented via RZZ(-gamma * w_{uv}) on qubits (u, v),
            since RZZ(theta) = exp(-i * (theta / 2) * Z tensor Z),
            matching exp(+i * (gamma * w_{uv} / 2) * Z_u Z_v) up to global phase
            exp(-i * gamma * w_{uv} / 2).
        Mixer layer: U_B(beta) = exp(-i * beta * B_hat)
            Implemented via RX(2 * beta) on each qubit u,
            since RX(theta) = exp(-i * (theta / 2) * X).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from qiskit import QuantumCircuit

from graphpilot.graph import GraphSpec


@dataclass(frozen=True)
class CircuitSummary:
    """Inspectable structural summary of a constructed QAOA circuit."""

    n_qubits: int
    n_parameters: int
    depth: int
    gate_counts: dict[str, int]
    p: int


def validate_qaoa_parameters(
    gammas: Sequence[float],
    betas: Sequence[float],
    *,
    p: int = 1,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate QAOA depth and finite real gamma/beta parameter vectors."""
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError(f"QAOA depth p must be an integer >= 1, got {p!r}.")
    if len(gammas) != p or len(betas) != p:
        raise ValueError(
            f"Expected {p} gamma and {p} beta values, got {len(gammas)} gammas and {len(betas)} betas."
        )

    clean_gammas: list[float] = []
    clean_betas: list[float] = []
    for i, g in enumerate(gammas):
        if isinstance(g, bool) or not isinstance(g, (int, float)):
            raise TypeError(f"gamma[{i}] must be a real number, got {type(g).__name__}.")
        gv = float(g)
        if not math.isfinite(gv):
            raise ValueError(f"gamma[{i}] must be finite, got {g!r}.")
        clean_gammas.append(gv)

    for i, b in enumerate(betas):
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise TypeError(f"beta[{i}] must be a real number, got {type(b).__name__}.")
        bv = float(b)
        if not math.isfinite(bv):
            raise ValueError(f"beta[{i}] must be finite, got {b!r}.")
        clean_betas.append(bv)

    return tuple(clean_gammas), tuple(clean_betas)


def build_qaoa_circuit(
    graph: GraphSpec,
    gammas: Sequence[float],
    betas: Sequence[float],
    *,
    p: int = 1,
    include_measurements: bool = False,
) -> QuantumCircuit:
    """Build a QAOA circuit for Max-Cut using canonical qubit indices ``0..n-1``."""
    g_vals, b_vals = validate_qaoa_parameters(gammas, betas, p=p)
    n = graph.n_nodes
    qc = QuantumCircuit(n, n if include_measurements else 0, name=f"qaoa_p{p}_{graph.name}")

    # Initial uniform superposition |+>^{otimes n}
    for qubit in range(n):
        qc.h(qubit)

    # Alternating cost separator and mixer layers
    for layer in range(p):
        gamma = g_vals[layer]
        beta = b_vals[layer]

        for edge in graph.edges:
            qc.rzz(-gamma * edge.weight, edge.u, edge.v)

        for qubit in range(n):
            qc.rx(2.0 * beta, qubit)

    if include_measurements:
        qc.measure(range(n), range(n))

    return qc


def summarize_circuit(circuit: QuantumCircuit, *, p: int) -> CircuitSummary:
    """Return depth, qubit count, parameter count, and gate counts for a circuit."""
    ops = {str(name): int(count) for name, count in circuit.count_ops().items()}
    return CircuitSummary(
        n_qubits=int(circuit.num_qubits),
        n_parameters=2 * p,
        depth=int(circuit.depth()),
        gate_counts=ops,
        p=p,
    )
