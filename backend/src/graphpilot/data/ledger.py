"""Versioned, append-only JSONL experiment ledger with strict validation and corruption reporting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from typing import Any, Iterable
import uuid

import networkx
import numpy
import qiskit
import qiskit_aer
import scipy

from graphpilot import __version__ as GRAPHPILOT_VERSION
from graphpilot.baselines.brute_force import ExactSolution
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import GeneratedGraph
from graphpilot.data.serialization import canonical_graph_dict, graph_from_canonical
from graphpilot.graph import GraphSpec
from graphpilot.qaoa.results import OptimizationResult


SCHEMA_VERSION = "1.1.0"
SUPPORTED_SCHEMA_VERSIONS = ("1.0.0", "1.1.0")

REQUIRED_RECORD_FIELDS = (
    "schema_version",
    "experiment_id",
    "timestamp_utc",
    "graph_id",
    "canonical_graph",
    "graph_family",
    "graph_config",
    "graph_seed",
    "graph_descriptors",
    "algorithm_name",
    "algorithm_version",
    "qaoa_p",
    "circuit_config",
    "initial_gammas",
    "initial_betas",
    "optimizer_name",
    "optimizer_settings",
    "evaluation_budget",
    "simulator_mode",
    "shots",
    "simulator_seed",
    "final_gammas",
    "final_betas",
    "best_expected_objective",
    "selected_bitstring",
    "partition_a",
    "partition_b",
    "actual_cut_value",
    "exact_optimum",
    "approximation_ratio",
    "evaluation_count",
    "execution_duration_seconds",
    "environment_versions",
    "status",
    "diagnostics",
)

V1_1_EXTRA_FIELDS = (
    "expected_approximation_ratio",
    "selected_solution_approximation_ratio",
)


class LedgerCorruptionError(ValueError):
    """Raised when a JSONL ledger contains malformed JSON or invalid record data."""

    def __init__(self, message: str, *, line_number: int, raw_line: str) -> None:
        super().__init__(f"Line {line_number}: {message}")
        self.line_number = line_number
        self.raw_line = raw_line


@dataclass(frozen=True)
class ExperimentRecord:
    """Single immutable experiment record conforming to ``SCHEMA_VERSION``."""

    schema_version: str
    experiment_id: str
    timestamp_utc: str
    graph_id: str
    canonical_graph: dict[str, Any]
    graph_family: str
    graph_config: dict[str, Any]
    graph_seed: int
    graph_descriptors: dict[str, Any]
    algorithm_name: str
    algorithm_version: str
    qaoa_p: int
    circuit_config: dict[str, Any]
    initial_gammas: list[float]
    initial_betas: list[float]
    optimizer_name: str
    optimizer_settings: dict[str, Any]
    evaluation_budget: int
    simulator_mode: str
    shots: int | None
    simulator_seed: int | None
    final_gammas: list[float]
    final_betas: list[float]
    best_expected_objective: float
    selected_bitstring: str
    partition_a: list[int | str]
    partition_b: list[int | str]
    actual_cut_value: float
    exact_optimum: float | None
    approximation_ratio: float | None
    evaluation_count: int
    execution_duration_seconds: float
    environment_versions: dict[str, str]
    status: str
    diagnostics: dict[str, Any]
    expected_approximation_ratio: float | None = None
    selected_solution_approximation_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def reconstruct_graph(self, *, name: str | None = None) -> GraphSpec:
        """Reconstruct the validated :class:`GraphSpec` stored inside this record."""
        label = name or f"{self.graph_family}_{self.graph_id[:8]}"
        return graph_from_canonical(self.canonical_graph, name=label)


def _check_finite_float_list(value: Any, field_name: str, expected_len: int) -> None:
    if not isinstance(value, list) or len(value) != expected_len:
        raise ValueError(f"{field_name} must be a list of length {expected_len}, got {value!r}.")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"{field_name} contains non-finite or non-numeric value: {item!r}.")


def _check_optional_finite_float(value: Any, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite float or None, got {value!r}.")


def _check_utc_timestamp(value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"timestamp_utc must be a non-empty ISO-8601 string, got {value!r}.")
    if not (value.endswith("Z") or value.endswith("+00:00")):
        raise ValueError(f"timestamp_utc must be explicitly UTC ('Z' or '+00:00'), got {value!r}.")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"timestamp_utc is not valid ISO-8601: {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(dt):
        raise ValueError(f"timestamp_utc must represent UTC time: {value!r}")


def validate_record_dict(data: dict[str, Any]) -> None:
    """Strictly validate a JSON-decoded experiment record dictionary."""
    if not isinstance(data, dict):
        raise ValueError(f"Record must be a JSON object, got {type(data).__name__}.")

    missing = [key for key in REQUIRED_RECORD_FIELDS if key not in data]
    if missing:
        raise ValueError(f"Record missing required fields: {missing}")

    if data["schema_version"] not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported schema_version {data['schema_version']!r}; expected one of {SUPPORTED_SCHEMA_VERSIONS}."
        )
    if data["schema_version"] == "1.1.0":
        missing_v11 = [key for key in V1_1_EXTRA_FIELDS if key not in data]
        if missing_v11:
            raise ValueError(f"Schema 1.1.0 record missing required fields: {missing_v11}")
    if not isinstance(data["experiment_id"], str) or not data["experiment_id"].strip():
        raise ValueError("experiment_id must be a non-empty string.")
    _check_utc_timestamp(data["timestamp_utc"])

    if not isinstance(data["graph_id"], str) or len(data["graph_id"]) != 64:
        raise ValueError(f"graph_id must be a 64-character SHA-256 hex digest, got {data['graph_id']!r}.")
    graph_from_canonical(data["canonical_graph"])

    for dict_field in (
        "graph_config",
        "graph_descriptors",
        "circuit_config",
        "optimizer_settings",
        "environment_versions",
        "diagnostics",
    ):
        if not isinstance(data[dict_field], dict):
            raise ValueError(f"{dict_field} must be a dict.")

    p = data["qaoa_p"]
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError(f"qaoa_p must be an integer >= 1, got {p!r}.")

    _check_finite_float_list(data["initial_gammas"], "initial_gammas", p)
    _check_finite_float_list(data["initial_betas"], "initial_betas", p)
    _check_finite_float_list(data["final_gammas"], "final_gammas", p)
    _check_finite_float_list(data["final_betas"], "final_betas", p)

    mode = data["simulator_mode"]
    if mode not in ("ideal", "sampled"):
        raise ValueError(f"simulator_mode must be 'ideal' or 'sampled', got {mode!r}.")
    shots = data["shots"]
    if mode == "ideal" and shots is not None:
        raise ValueError("shots must be None in ideal simulator_mode.")
    if mode == "sampled" and (isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0):
        raise ValueError(f"shots must be a positive integer in sampled mode, got {shots!r}.")

    if isinstance(data["evaluation_budget"], bool) or not isinstance(data["evaluation_budget"], int) or data["evaluation_budget"] <= 0:
        raise ValueError(f"evaluation_budget must be a positive int, got {data['evaluation_budget']!r}.")
    if isinstance(data["evaluation_count"], bool) or not isinstance(data["evaluation_count"], int) or data["evaluation_count"] < 0:
        raise ValueError(f"evaluation_count must be a non-negative int, got {data['evaluation_count']!r}.")

    for req_float in ("best_expected_objective", "actual_cut_value", "execution_duration_seconds"):
        val = data[req_float]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{req_float} must be a finite number, got {val!r}.")
    if float(data["execution_duration_seconds"]) < 0.0:
        raise ValueError("execution_duration_seconds must be non-negative.")

    _check_optional_finite_float(data["exact_optimum"], "exact_optimum")
    _check_optional_finite_float(data["approximation_ratio"], "approximation_ratio")
    if "expected_approximation_ratio" in data:
        _check_optional_finite_float(data["expected_approximation_ratio"], "expected_approximation_ratio")
    if "selected_solution_approximation_ratio" in data:
        _check_optional_finite_float(
            data["selected_solution_approximation_ratio"],
            "selected_solution_approximation_ratio",
        )

    if not isinstance(data["selected_bitstring"], str) or not data["selected_bitstring"]:
        raise ValueError("selected_bitstring must be a non-empty string.")
    if not isinstance(data["partition_a"], list) or not isinstance(data["partition_b"], list):
        raise ValueError("partition_a and partition_b must be lists.")
    if data["status"] not in ("completed", "failed"):
        raise ValueError(f"status must be 'completed' or 'failed', got {data['status']!r}.")


def current_environment_versions() -> dict[str, str]:
    """Capture minimal reproducible runtime/package version identifiers."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "graphpilot": str(GRAPHPILOT_VERSION),
        "qiskit": str(qiskit.__version__),
        "qiskit_aer": str(qiskit_aer.__version__),
        "numpy": str(numpy.__version__),
        "scipy": str(scipy.__version__),
        "networkx": str(networkx.__version__),
    }


def build_experiment_record(
    generated: GeneratedGraph,
    opt_result: OptimizationResult,
    *,
    exact_solution: ExactSolution | None = None,
    experiment_id: str | None = None,
    timestamp_utc: str | None = None,
    status: str = "completed",
    diagnostics: dict[str, Any] | None = None,
) -> ExperimentRecord:
    """Build a validated :class:`ExperimentRecord` from a real QAOA run."""
    sim = opt_result.final_simulation
    descriptors = extract_descriptors(generated.graph)
    exp_id = experiment_id or str(uuid.uuid4())
    ts = timestamp_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    diag: dict[str, Any] = {
        "optimizer_success": bool(opt_result.success),
        "optimizer_message": opt_result.message,
    }
    if diagnostics:
        diag.update(diagnostics)

    record = ExperimentRecord(
        schema_version=SCHEMA_VERSION,
        experiment_id=exp_id,
        timestamp_utc=ts,
        graph_id=generated.graph_id,
        canonical_graph=canonical_graph_dict(generated.graph),
        graph_family=generated.family,
        graph_config=dict(generated.config),
        graph_seed=int(generated.seed),
        graph_descriptors=descriptors.to_dict(),
        algorithm_name="qaoa_maxcut",
        algorithm_version=str(GRAPHPILOT_VERSION),
        qaoa_p=int(opt_result.p),
        circuit_config={
            "cost_gate": "rzz(-gamma * weight)",
            "mixer_gate": "rx(2 * beta)",
            "depth": int(sim.circuit_depth),
            "gate_counts": dict(sim.gate_counts),
        },
        initial_gammas=[float(v) for v in opt_result.initial_gammas],
        initial_betas=[float(v) for v in opt_result.initial_betas],
        optimizer_name=str(opt_result.optimizer_name),
        optimizer_settings={"maxiter": int(opt_result.maxiter)},
        evaluation_budget=int(opt_result.maxiter),
        simulator_mode=str(opt_result.mode),
        shots=opt_result.shots,
        simulator_seed=opt_result.seed,
        final_gammas=[float(v) for v in opt_result.final_gammas],
        final_betas=[float(v) for v in opt_result.final_betas],
        best_expected_objective=float(sim.expected_cut),
        selected_bitstring=str(sim.best_bitstring),
        partition_a=list(sim.best_cut_eval.partition_a),
        partition_b=list(sim.best_cut_eval.partition_b),
        actual_cut_value=float(sim.best_cut_eval.cut_value),
        exact_optimum=None if exact_solution is None else float(exact_solution.optimal_cut),
        approximation_ratio=opt_result.approximation_ratio_expected,
        expected_approximation_ratio=opt_result.approximation_ratio_expected,
        selected_solution_approximation_ratio=opt_result.approximation_ratio_best_bitstring,
        evaluation_count=int(opt_result.n_evaluations),
        execution_duration_seconds=float(opt_result.elapsed_seconds),
        environment_versions=current_environment_versions(),
        status=status,
        diagnostics=diag,
    )
    validate_record_dict(record.to_dict())
    return record


class ExperimentLedger(ABC):
    """Abstract storage interface for append-only experiment records."""

    @abstractmethod
    def append(self, record: ExperimentRecord) -> None:
        """Validate and append a single record without modifying existing entries."""

    @abstractmethod
    def read_all(self) -> list[ExperimentRecord]:
        """Read and validate all records in append order."""


class JsonlExperimentLedger(ExperimentLedger):
    """Append-only JSONL ledger storing one validated JSON object per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _existing_experiment_ids(self) -> set[str]:
        if not self.path.exists():
            return set()
        return {rec.experiment_id for rec in self.read_all()}

    def append(self, record: ExperimentRecord) -> None:
        payload = record.to_dict() if isinstance(record, ExperimentRecord) else record
        validate_record_dict(payload)

        existing_ids = self._existing_experiment_ids()
        if payload["experiment_id"] in existing_ids:
            raise ValueError(f"Duplicate experiment_id {payload['experiment_id']!r} is not allowed.")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(serialized + "\n")

    def iter_records(self) -> Iterable[ExperimentRecord]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line_number, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    raise LedgerCorruptionError(
                        "Unexpected blank line in JSONL ledger.",
                        line_number=line_number,
                        raw_line=raw,
                    )
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise LedgerCorruptionError(
                        f"Malformed JSON: {exc.msg}",
                        line_number=line_number,
                        raw_line=raw,
                    ) from exc
                try:
                    validate_record_dict(data)
                except ValueError as exc:
                    raise LedgerCorruptionError(
                        f"Schema validation failed: {exc}",
                        line_number=line_number,
                        raw_line=raw,
                    ) from exc
                yield ExperimentRecord(**data)

    def read_all(self) -> list[ExperimentRecord]:
        return list(self.iter_records())
