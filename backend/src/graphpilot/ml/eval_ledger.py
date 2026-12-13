"""Deterministic Sobol parameter candidate generation and append-only evaluation JSONL ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable
import uuid

from scipy.stats import qmc

from graphpilot import __version__ as GRAPHPILOT_VERSION
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import GeneratedGraph, generate_graph
from graphpilot.data.ledger import LedgerCorruptionError, current_environment_versions
from graphpilot.data.serialization import canonical_graph_dict, graph_from_canonical
from graphpilot.qaoa.simulator import simulate_qaoa


EVAL_RECORD_TYPE = "qaoa_parameter_evaluation"
EVAL_SCHEMA_VERSION = "1.0.0"

GAMMA_SCALED_DOMAIN = (0.0, 2.0 * math.pi)
BETA_DOMAIN = (0.0, math.pi)

REQUIRED_EVAL_FIELDS = (
    "schema_version",
    "record_type",
    "evaluation_id",
    "timestamp_utc",
    "graph_id",
    "canonical_graph",
    "graph_family",
    "graph_config",
    "graph_seed",
    "graph_descriptors",
    "candidate_id",
    "candidate_index",
    "sampling_method",
    "sampling_seed",
    "gamma_scaled",
    "beta",
    "gamma",
    "qaoa_p",
    "simulator_mode",
    "expected_cut",
    "total_weight",
    "simulated_normalized_expected_cut",
    "execution_duration_seconds",
    "environment_versions",
    "status",
    "error_message",
)


@dataclass(frozen=True)
class ParameterCandidate:
    """Single scale-normalized QAOA p=1 parameter candidate."""

    candidate_index: int
    candidate_id: str
    gamma_scaled: float
    beta: float


@dataclass(frozen=True)
class ParameterEvaluationRecord:
    """One genuine ideal-simulator QAOA p=1 evaluation on one graph and candidate."""

    schema_version: str
    record_type: str
    evaluation_id: str
    timestamp_utc: str
    graph_id: str
    canonical_graph: dict[str, Any]
    graph_family: str
    graph_config: dict[str, Any]
    graph_seed: int
    graph_descriptors: dict[str, Any]
    candidate_id: str
    candidate_index: int
    sampling_method: str
    sampling_seed: int
    gamma_scaled: float
    beta: float
    gamma: float
    qaoa_p: int
    simulator_mode: str
    expected_cut: float
    total_weight: float
    simulated_normalized_expected_cut: float
    execution_duration_seconds: float
    environment_versions: dict[str, str]
    status: str
    error_message: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_sobol_candidates(
    n_candidates: int = 32,
    *,
    seed: int = 42,
    gamma_scaled_bounds: tuple[float, float] = GAMMA_SCALED_DOMAIN,
    beta_bounds: tuple[float, float] = BETA_DOMAIN,
) -> list[ParameterCandidate]:
    """Generate deterministic scrambled Sobol candidates in ``(gamma_scaled, beta)``."""
    if isinstance(n_candidates, bool) or not isinstance(n_candidates, int) or n_candidates <= 0:
        raise ValueError(f"n_candidates must be a positive integer, got {n_candidates!r}.")
    sampler = qmc.Sobol(d=2, scramble=True, seed=int(seed))
    unit_points = sampler.random(n=n_candidates)
    scaled = qmc.scale(
        unit_points,
        [gamma_scaled_bounds[0], beta_bounds[0]],
        [gamma_scaled_bounds[1], beta_bounds[1]],
    )
    candidates: list[ParameterCandidate] = []
    for idx, (gs, b) in enumerate(scaled):
        candidates.append(
            ParameterCandidate(
                candidate_index=idx,
                candidate_id=f"sobol_s{int(seed)}_c{idx:04d}",
                gamma_scaled=float(gs),
                beta=float(b),
            )
        )
    return candidates


def validate_eval_record_dict(data: dict[str, Any]) -> None:
    """Strictly validate a single parameter-evaluation record dictionary."""
    if not isinstance(data, dict):
        raise ValueError(f"Evaluation record must be a dict, got {type(data).__name__}.")
    missing = [key for key in REQUIRED_EVAL_FIELDS if key not in data]
    if missing:
        raise ValueError(f"Evaluation record missing required fields: {missing}")
    if data["schema_version"] != EVAL_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported eval schema_version {data['schema_version']!r}; expected {EVAL_SCHEMA_VERSION!r}."
        )
    if data["record_type"] != EVAL_RECORD_TYPE:
        raise ValueError(f"Invalid record_type {data['record_type']!r}; expected {EVAL_RECORD_TYPE!r}.")
    if data["qaoa_p"] != 1:
        raise ValueError(f"Gate 5 dataset requires qaoa_p == 1, got {data['qaoa_p']!r}.")
    if data["simulator_mode"] != "ideal":
        raise ValueError(f"Gate 5 dataset requires simulator_mode == 'ideal', got {data['simulator_mode']!r}.")

    graph_from_canonical(data["canonical_graph"])
    if float(data["total_weight"]) <= 0.0:
        raise ValueError("Edge-less graphs (total_weight <= 0) cannot enter ML evaluation ledger.")

    for num_field in (
        "gamma_scaled",
        "beta",
        "gamma",
        "expected_cut",
        "total_weight",
        "simulated_normalized_expected_cut",
        "execution_duration_seconds",
    ):
        val = data[num_field]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{num_field} must be a finite number, got {val!r}.")

    target = float(data["simulated_normalized_expected_cut"])
    if target < -1e-9 or target > 1.0 + 1e-9:
        raise ValueError(f"simulated_normalized_expected_cut out of [0, 1] bounds: {target}")


class ParameterEvaluationLedger:
    """Append-only JSONL ledger for individual QAOA parameter evaluations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append_many(self, records: Iterable[ParameterEvaluationRecord]) -> int:
        existing_ids: set[str] = set()
        if self.path.exists():
            for rec in self.read_all():
                existing_ids.add(rec.evaluation_id)

        validated_lines: list[str] = []
        for record in records:
            payload = record.to_dict() if isinstance(record, ParameterEvaluationRecord) else record
            validate_eval_record_dict(payload)
            eid = payload["evaluation_id"]
            if eid in existing_ids:
                raise ValueError(f"Duplicate evaluation_id {eid!r} is not allowed.")
            existing_ids.add(eid)
            validated_lines.append(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            )

        if not validated_lines:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for line in validated_lines:
                fh.write(line + "\n")
        return len(validated_lines)

    def append(self, record: ParameterEvaluationRecord) -> None:
        self.append_many([record])

    def iter_records(self) -> Iterable[ParameterEvaluationRecord]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line_number, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    raise LedgerCorruptionError(
                        "Unexpected blank line in parameter evaluation ledger.",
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
                    validate_eval_record_dict(data)
                except ValueError as exc:
                    raise LedgerCorruptionError(
                        f"Schema validation failed: {exc}",
                        line_number=line_number,
                        raw_line=raw,
                    ) from exc
                yield ParameterEvaluationRecord(**data)

    def read_all(self) -> list[ParameterEvaluationRecord]:
        return list(self.iter_records())


def build_gate5_graph_suite(
    *,
    graphs_per_family: int = 10,
    seed_base: int = 1000,
) -> tuple[list[GeneratedGraph], list[dict[str, Any]]]:
    """Generate a reproducible diverse graph suite (default: 60 unique graphs, 10 per family).

    Excludes duplicate graph fingerprints and edge-less graphs, recording every exclusion.
    """
    selected: list[GeneratedGraph] = []
    exclusions: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    families_specs: list[tuple[str, list[tuple[int, dict[str, Any]]]]] = [
        (
            "path",
            [(n, {"weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 8])],
        ),
        (
            "cycle",
            [(n, {"weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 7])],
        ),
        (
            "erdos_renyi",
            [(n, {"p": 0.45 if i % 3 == 0 else (0.6 if i % 3 == 1 else 0.75), "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 6])],
        ),
        (
            "watts_strogatz",
            [(n, {"k": 2 if n <= 6 else 4, "p": 0.25 if i % 2 == 0 else 0.5, "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 8])],
        ),
        (
            "barabasi_albert",
            [(n, {"m": 1 if n <= 5 else 2, "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 9])],
        ),
        (
            "random_regular",
            [(n, {"d": 2 if n % 2 == 1 else (3 if i % 2 == 1 else 2), "weighted": (i % 2 == 1), "weight_low": 0.5, "weight_high": 2.5}) for i, n in enumerate([4, 5, 6, 7, 8, 9, 10, 11, 12, 8])],
        ),
    ]

    for fam_idx, (family, spec_list) in enumerate(families_specs):
        count = 0
        attempt = 0
        while count < graphs_per_family and attempt < graphs_per_family * 20:
            n_nodes, raw_kwargs = spec_list[count % len(spec_list)]
            seed = seed_base + fam_idx * 1000 + attempt
            attempt += 1
            gen = generate_graph(family, n_nodes, seed=seed, **raw_kwargs)
            if gen.graph.n_edges == 0:
                exclusions.append({"family": family, "seed": seed, "graph_id": gen.graph_id, "reason": "no_edges"})
                continue
            if gen.graph_id in seen_ids:
                exclusions.append({"family": family, "seed": seed, "graph_id": gen.graph_id, "reason": "duplicate_fingerprint"})
                continue
            seen_ids.add(gen.graph_id)
            selected.append(gen)
            count += 1

    return selected, exclusions


def generate_parameter_dataset(
    ledger_path: str | Path,
    manifest_path: str | Path,
    *,
    graphs_per_family: int = 10,
    n_candidates: int = 32,
    graph_seed_base: int = 1000,
    candidate_seed: int = 42,
) -> dict[str, Any]:
    """Generate real ideal QAOA p=1 parameter evaluation records and write JSONL + manifest."""
    graphs, exclusions = build_gate5_graph_suite(
        graphs_per_family=graphs_per_family,
        seed_base=graph_seed_base,
    )
    candidates = generate_sobol_candidates(n_candidates=n_candidates, seed=candidate_seed)
    env_versions = current_environment_versions()
    ledger = ParameterEvaluationLedger(ledger_path)

    records: list[ParameterEvaluationRecord] = []
    for gen in graphs:
        desc = extract_descriptors(gen.graph)
        if desc.mean_weight is None or desc.mean_weight <= 0.0:
            exclusions.append({"family": gen.family, "seed": gen.seed, "graph_id": gen.graph_id, "reason": "invalid_mean_weight"})
            continue
        desc_dict = desc.to_dict()
        canon_dict = canonical_graph_dict(gen.graph)

        for cand in candidates:
            actual_gamma = cand.gamma_scaled / desc.mean_weight
            sim = simulate_qaoa(
                gen.graph,
                [actual_gamma],
                [cand.beta],
                p=1,
                mode="ideal",
                seed=None,
            )
            norm_exp = float(sim.expected_cut / sim.total_weight)
            ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            eval_id = f"{gen.graph_id[:16]}_{cand.candidate_id}_{uuid.uuid4().hex[:8]}"
            records.append(
                ParameterEvaluationRecord(
                    schema_version=EVAL_SCHEMA_VERSION,
                    record_type=EVAL_RECORD_TYPE,
                    evaluation_id=eval_id,
                    timestamp_utc=ts,
                    graph_id=gen.graph_id,
                    canonical_graph=canon_dict,
                    graph_family=gen.family,
                    graph_config=dict(gen.config),
                    graph_seed=int(gen.seed),
                    graph_descriptors=desc_dict,
                    candidate_id=cand.candidate_id,
                    candidate_index=cand.candidate_index,
                    sampling_method="sobol_scrambled",
                    sampling_seed=int(candidate_seed),
                    gamma_scaled=float(cand.gamma_scaled),
                    beta=float(cand.beta),
                    gamma=float(actual_gamma),
                    qaoa_p=1,
                    simulator_mode="ideal",
                    expected_cut=float(sim.expected_cut),
                    total_weight=float(sim.total_weight),
                    simulated_normalized_expected_cut=norm_exp,
                    execution_duration_seconds=float(sim.elapsed_seconds),
                    environment_versions=env_versions,
                    status="completed",
                    error_message=None,
                )
            )

    written = ledger.append_many(records)

    family_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    weighted_count = 0
    for gen in graphs:
        family_counts[gen.family] = family_counts.get(gen.family, 0) + 1
        key = str(gen.graph.n_nodes)
        node_counts[key] = node_counts.get(key, 0) + 1
        if gen.config.get("weighted", False):
            weighted_count += 1

    manifest = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "record_type": EVAL_RECORD_TYPE,
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "ledger_path": str(ledger_path),
        "graphpilot_version": str(GRAPHPILOT_VERSION),
        "n_unique_graphs": len(graphs),
        "n_weighted_graphs": weighted_count,
        "n_unweighted_graphs": len(graphs) - weighted_count,
        "n_candidates_per_graph": len(candidates),
        "n_evaluations_written": written,
        "family_counts": dict(sorted(family_counts.items())),
        "node_size_distribution": dict(sorted(node_counts.items(), key=lambda kv: int(kv[0]))),
        "graph_seed_base": int(graph_seed_base),
        "candidate_sampling": {
            "method": "sobol_scrambled",
            "seed": int(candidate_seed),
            "gamma_scaled_domain": list(GAMMA_SCALED_DOMAIN),
            "beta_domain": list(BETA_DOMAIN),
            "gamma_transform": "gamma = gamma_scaled / mean_edge_weight",
        },
        "simulator": {"mode": "ideal", "qaoa_p": 1},
        "exclusions": exclusions,
        "environment_versions": env_versions,
    }
    m_path = Path(manifest_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
