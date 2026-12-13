"""Gate 4 tests: graph generator, descriptors, canonical serialization, and JSONL ledger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from graphpilot.baselines.brute_force import solve_maxcut_exact
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import generate_graph
from graphpilot.data.ledger import (
    SCHEMA_VERSION,
    JsonlExperimentLedger,
    LedgerCorruptionError,
    build_experiment_record,
)
from graphpilot.data.serialization import canonical_graph_dict, graph_fingerprint, graph_from_canonical
from graphpilot.graph import build_graph
from graphpilot.qaoa.optimizer import optimize_qaoa


@pytest.mark.parametrize(
    ("family", "kwargs"),
    [
        ("path", {}),
        ("cycle", {}),
        ("erdos_renyi", {"p": 0.5}),
        ("watts_strogatz", {"k": 2, "p": 0.3}),
        ("barabasi_albert", {"m": 2}),
        ("random_regular", {"d": 2}),
        ("erdos_renyi", {"p": 0.6, "weighted": True, "weight_low": 0.5, "weight_high": 3.0}),
    ],
)
def test_same_seed_produces_identical_canonical_graph(family: str, kwargs: dict) -> None:
    g1 = generate_graph(family, 6, seed=123, **kwargs)
    g2 = generate_graph(family, 6, seed=123, **kwargs)
    assert g1.graph_id == g2.graph_id
    assert canonical_graph_dict(g1.graph) == canonical_graph_dict(g2.graph)
    assert g1.graph.nodes == tuple(range(6))


def test_graph_families_obey_structural_constraints() -> None:
    p6 = generate_graph("path", 6, seed=1)
    assert p6.graph.n_nodes == 6 and p6.graph.n_edges == 5

    c6 = generate_graph("cycle", 6, seed=1)
    c6_desc = extract_descriptors(c6.graph)
    assert c6_desc.n_edges == 6
    assert c6_desc.min_degree == 2 and c6_desc.max_degree == 2

    rr = generate_graph("random_regular", 6, d=3, seed=7)
    rr_desc = extract_descriptors(rr.graph)
    assert rr_desc.min_degree == 3 and rr_desc.max_degree == 3
    assert rr_desc.degree_variance == pytest.approx(0.0)

    ba = generate_graph("barabasi_albert", 8, m=2, seed=5)
    assert ba.graph.n_nodes == 8
    assert ba.graph.n_edges == 2 * (8 - 2)

    ws = generate_graph("watts_strogatz", 8, k=4, p=0.25, seed=9)
    assert ws.graph.n_nodes == 8
    assert ws.graph.n_edges == 16

    er_w = generate_graph("erdos_renyi", 6, p=0.7, weighted=True, weight_low=1.5, weight_high=4.5, seed=11)
    assert all(1.5 <= e.weight <= 4.5 for e in er_w.graph.edges)


def test_invalid_graph_generation_parameters_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported graph family"):
        generate_graph("hypercube", 6)
    with pytest.raises(ValueError, match="n_nodes must be in"):
        generate_graph("path", 3)
    with pytest.raises(ValueError, match="n_nodes must be in"):
        generate_graph("path", 13)
    with pytest.raises(ValueError, match="probability p"):
        generate_graph("erdos_renyi", 6, p=1.2)
    with pytest.raises(ValueError, match="even integer"):
        generate_graph("watts_strogatz", 6, k=3, p=0.2)
    with pytest.raises(ValueError, match="1 <= m < n_nodes"):
        generate_graph("barabasi_albert", 6, m=6)
    with pytest.raises(ValueError, match="n\\*d even"):
        generate_graph("random_regular", 5, d=3)
    with pytest.raises(ValueError, match="weight_low"):
        generate_graph("path", 4, weighted=True, weight_low=3.0, weight_high=1.0)


def test_descriptors_match_manual_calculations() -> None:
    # Weighted triangle: (0,1,1.0), (1,2,2.0), (0,2,3.0)
    g = build_graph([0, 1, 2], [(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0)], name="wtri")
    d = extract_descriptors(g)
    assert d.n_nodes == 3
    assert d.n_edges == 3
    assert d.density == pytest.approx(1.0)
    assert d.min_degree == 2 and d.max_degree == 2
    assert d.mean_degree == pytest.approx(2.0)
    assert d.degree_variance == pytest.approx(0.0)
    assert d.n_components == 1
    assert d.clustering_coefficient == pytest.approx(1.0)
    assert d.min_weight == pytest.approx(1.0)
    assert d.max_weight == pytest.approx(3.0)
    assert d.mean_weight == pytest.approx(2.0)
    assert d.std_weight == pytest.approx(math.sqrt(2.0 / 3.0))
    assert d.total_weight == pytest.approx(6.0)


def test_disconnected_graph_and_isolated_nodes_descriptors() -> None:
    # Edge (0,1,2.0) plus two isolated nodes 2, 3
    g = build_graph([0, 1, 2, 3], [(0, 1, 2.0)], name="disc")
    d = extract_descriptors(g)
    assert d.n_nodes == 4
    assert d.n_edges == 1
    assert d.n_components == 3
    assert d.min_degree == 0 and d.max_degree == 1
    assert d.mean_degree == pytest.approx(0.5)
    assert d.degree_variance == pytest.approx(0.25)
    assert d.clustering_coefficient == pytest.approx(0.0)
    assert d.min_weight == pytest.approx(2.0)

    # Completely edge-less graph
    empty = generate_graph("erdos_renyi", 4, p=0.0, seed=1)
    ed = extract_descriptors(empty.graph)
    assert ed.n_edges == 0
    assert ed.n_components == 4
    assert ed.min_weight is None
    assert ed.max_weight is None
    assert ed.mean_weight is None
    assert ed.std_weight is None
    assert ed.total_weight == pytest.approx(0.0)


def test_canonical_fingerprint_is_stable_across_insertion_order_and_name() -> None:
    g1 = build_graph([2, 0, 1], [(2, 1, 3.0), (0, 2, 1.0)], name="first")
    g2 = build_graph([0, 1, 2], [(0, 2, 1.0), (1, 2, 3.0)], name="second")
    assert graph_fingerprint(g1) == graph_fingerprint(g2)
    reconstructed = graph_from_canonical(canonical_graph_dict(g1), name="copy")
    assert graph_fingerprint(reconstructed) == graph_fingerprint(g1)
    assert reconstructed.edges == g1.edges


def _make_sample_record(seed: int = 42, experiment_id: str | None = None):
    gen = generate_graph("cycle", 4, seed=seed)
    exact = solve_maxcut_exact(gen.graph)
    opt = optimize_qaoa(
        gen.graph,
        p=1,
        mode="ideal",
        seed=seed,
        maxiter=10,
        exact_optimum=exact.optimal_cut,
    )
    return gen, exact, opt, build_experiment_record(
        gen,
        opt,
        exact_solution=exact,
        experiment_id=experiment_id,
    )


def test_ledger_append_read_back_immutability_and_reconstruction(tmp_path: Path) -> None:
    ledger_path = tmp_path / "experiments.jsonl"
    ledger = JsonlExperimentLedger(ledger_path)

    gen1, exact1, _, rec1 = _make_sample_record(seed=1, experiment_id="exp-001")
    ledger.append(rec1)
    content_after_first = ledger_path.read_text(encoding="utf-8")

    _, _, _, rec2 = _make_sample_record(seed=2, experiment_id="exp-002")
    ledger.append(rec2)
    content_after_second = ledger_path.read_text(encoding="utf-8")

    # Existing record bytes remain strictly untouched
    assert content_after_second.startswith(content_after_first)

    loaded = ledger.read_all()
    assert len(loaded) == 2
    assert loaded[0].schema_version == SCHEMA_VERSION
    assert loaded[0].experiment_id == "exp-001"
    assert loaded[1].experiment_id == "exp-002"

    rebuilt = loaded[0].reconstruct_graph()
    assert graph_fingerprint(rebuilt) == gen1.graph_id
    assert rebuilt.edges == gen1.graph.edges
    assert loaded[0].exact_optimum == pytest.approx(exact1.optimal_cut)
    assert loaded[0].optimizer_settings == {"maxiter": 10}


def test_ledger_rejects_invalid_and_duplicate_records(tmp_path: Path) -> None:
    ledger_path = tmp_path / "experiments.jsonl"
    ledger = JsonlExperimentLedger(ledger_path)
    _, _, _, rec = _make_sample_record(seed=42, experiment_id="exp-dup")
    ledger.append(rec)

    with pytest.raises(ValueError, match="Duplicate experiment_id"):
        ledger.append(rec)

    bad_payload = rec.to_dict()
    bad_payload["experiment_id"] = "exp-bad"
    bad_payload["best_expected_objective"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        ledger.append(bad_payload)  # type: ignore[arg-type]

    missing_payload = rec.to_dict()
    del missing_payload["schema_version"]
    with pytest.raises(ValueError, match="missing required fields"):
        ledger.append(missing_payload)  # type: ignore[arg-type]


def test_ledger_reports_corrupt_line_number(tmp_path: Path) -> None:
    ledger_path = tmp_path / "corrupt.jsonl"
    ledger = JsonlExperimentLedger(ledger_path)
    _, _, _, rec = _make_sample_record(seed=7, experiment_id="exp-good")
    ledger.append(rec)

    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write("{not valid json\n")

    with pytest.raises(LedgerCorruptionError, match="Line 2"):
        ledger.read_all()

    bad_schema_path = tmp_path / "bad_schema.jsonl"
    bad_schema_path.write_text(json.dumps({"hello": "world"}) + "\n", encoding="utf-8")
    with pytest.raises(LedgerCorruptionError, match="Line 1"):
        JsonlExperimentLedger(bad_schema_path).read_all()
