"""Gate 5 tests: Part A data-integrity audit and offline ML surrogate pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from graphpilot.baselines.brute_force import solve_maxcut_exact
from graphpilot.data.generator import generate_graph
from graphpilot.data.ledger import (
    SCHEMA_VERSION,
    build_experiment_record,
    validate_record_dict,
)
from graphpilot.maxcut import evaluate_qiskit_bitstring, qiskit_bitstring_to_assignment
from graphpilot.ml.eval_ledger import (
    ParameterEvaluationLedger,
    generate_parameter_dataset,
    generate_sobol_candidates,
)
from graphpilot.ml.features import (
    FORBIDDEN_LEAKAGE_FIELDS,
    build_feature_matrix,
    extract_feature_row,
    validate_dataset_records,
)
from graphpilot.ml.splits import create_graph_splits, partition_records_by_split
from graphpilot.ml.training import _to_object_array, evaluate_predictions, train_and_evaluate
from graphpilot.qaoa.optimizer import optimize_qaoa
from graphpilot.qaoa.simulator import simulate_qaoa


def test_part_a_bitstring_partition_and_cut_consistency() -> None:
    # Reproduce the exact Qiskit basis state for partition_a=[1,2,3], partition_b=[0,4,5]
    qc = QuantumCircuit(6)
    for qubit in (0, 4, 5):
        qc.x(qubit)
    probs = Statevector.from_instruction(qc).probabilities_dict()
    assert list(probs.keys()) == ["110001"]

    gen = generate_graph("erdos_renyi", 6, seed=42, p=0.5, weighted=True, weight_low=0.5, weight_high=2.5)
    ev = evaluate_qiskit_bitstring(gen.graph, "110001")
    assert qiskit_bitstring_to_assignment("110001", 6) == (1, 0, 0, 0, 1, 1)
    assert ev.partition_a == (1, 2, 3)
    assert ev.partition_b == (0, 4, 5)
    assert ev.cut_value == pytest.approx(10.841341)

    # Check explicit approximation-ratio fields in schema 1.1.0
    exact = solve_maxcut_exact(gen.graph)
    opt = optimize_qaoa(gen.graph, p=1, mode="ideal", seed=42, maxiter=15, exact_optimum=exact.optimal_cut)
    rec = build_experiment_record(gen, opt, exact_solution=exact, experiment_id="audit-v11")
    assert rec.schema_version == SCHEMA_VERSION == "1.1.0"
    assert rec.expected_approximation_ratio == pytest.approx(rec.best_expected_objective / exact.optimal_cut)
    assert rec.selected_solution_approximation_ratio == pytest.approx(rec.actual_cut_value / exact.optimal_cut)
    assert rec.approximation_ratio == pytest.approx(rec.expected_approximation_ratio)

    # Verify v1.0.0 backward compatibility
    legacy = rec.to_dict()
    legacy["schema_version"] = "1.0.0"
    del legacy["expected_approximation_ratio"]
    del legacy["selected_solution_approximation_ratio"]
    validate_record_dict(legacy)


def test_deterministic_sobol_candidates() -> None:
    c1 = generate_sobol_candidates(16, seed=7)
    c2 = generate_sobol_candidates(16, seed=7)
    assert len(c1) == 16
    assert c1 == c2
    assert all(0.0 <= c.gamma_scaled <= 2.0 * math.pi for c in c1)
    assert all(0.0 <= c.beta <= math.pi for c in c1)


def test_same_graph_and_params_reproduce_ideal_objective() -> None:
    gen = generate_graph("cycle", 5, seed=11)
    r1 = simulate_qaoa(gen.graph, [0.5], [0.3], p=1, mode="ideal")
    r2 = simulate_qaoa(gen.graph, [0.5], [0.3], p=1, mode="ideal")
    r3 = simulate_qaoa(gen.graph, [1.2], [0.8], p=1, mode="ideal")
    assert r1.expected_cut == pytest.approx(r2.expected_cut, abs=1e-12)
    assert not math.isclose(r1.expected_cut, r3.expected_cut, abs_tol=1e-6)


def test_full_mini_gate5_pipeline(tmp_path: Path) -> None:
    ledger_path = tmp_path / "evals.jsonl"
    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "artifacts"

    # 3 graphs/family * 6 families = 18 graphs, 8 candidates each = 144 real ideal evals
    manifest = generate_parameter_dataset(
        ledger_path,
        manifest_path,
        graphs_per_family=3,
        n_candidates=8,
        graph_seed_base=500,
        candidate_seed=19,
    )
    assert manifest["n_unique_graphs"] == 18
    assert manifest["n_evaluations_written"] == 144

    records = ParameterEvaluationLedger(ledger_path).read_all()
    summary = validate_dataset_records(records, expected_candidates_per_graph=8)
    assert summary["valid"] is True
    assert summary["n_records"] == 144

    # Feature leakage check
    for rec in records[:5]:
        row = extract_feature_row(rec)
        assert not FORBIDDEN_LEAKAGE_FIELDS.intersection(row.keys())
        assert rec.simulated_normalized_expected_cut == pytest.approx(
            rec.expected_cut / rec.total_weight, abs=1e-12
        )

    # Reject edge-less record from training validation
    bad_rec = records[0].to_dict()
    bad_rec["total_weight"] = 0.0
    from graphpilot.ml.eval_ledger import ParameterEvaluationRecord
    with pytest.raises(ValueError, match="Edge-less"):
        validate_dataset_records([ParameterEvaluationRecord(**bad_rec)])

    # Disjoint graph-level splits
    splits = create_graph_splits(records, seed=42, train_ratio=0.70, val_ratio=0.15)
    splits.verify_disjoint()
    tr, va, te = partition_records_by_split(records, splits)
    assert {r.graph_id for r in tr}.isdisjoint({r.graph_id for r in va})
    assert {r.graph_id for r in tr}.isdisjoint({r.graph_id for r in te})
    assert {r.graph_id for r in va}.isdisjoint({r.graph_id for r in te})
    assert len(tr) + len(va) + len(te) == len(records)

    # Train & evaluate all 3 models
    report = train_and_evaluate(records, splits, out_dir, seed=42)
    assert report["selected_model"] in ("dummy_mean", "random_forest", "extra_trees")
    for model_name in ("dummy_mean", "random_forest", "extra_trees"):
        m = report["test_metrics"][model_name]
        assert math.isfinite(m["mae"])
        assert math.isfinite(m["rmse"])
        assert math.isfinite(m["top1_regret_mean"])
        assert math.isfinite(m["top5_regret_mean"])

    # Artifact reload reproducibility check
    rf_path = report["model_artifacts"]["random_forest"]
    reloaded = joblib.load(rf_path)
    x_te_num, f_te, y_te, g_te = build_feature_matrix(te)
    X_te = _to_object_array(x_te_num, f_te)
    preds = reloaded.predict(X_te)
    assert np.all(np.isfinite(preds))
    re_eval = evaluate_predictions(y_te, preds, g_te)
    assert re_eval["mae"] == pytest.approx(report["test_metrics"]["random_forest"]["mae"], abs=1e-12)
