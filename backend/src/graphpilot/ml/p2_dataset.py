"""Gate 10: 4D Sobol parameter sampling, pilot, and p=2 evaluation dataset generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any, Iterable, Sequence
import uuid

from scipy.stats import qmc

from graphpilot import __version__ as GRAPHPILOT_VERSION
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.generator import GeneratedGraph, SUPPORTED_FAMILIES, generate_graph
from graphpilot.data.ledger import LedgerCorruptionError, current_environment_versions
from graphpilot.data.serialization import canonical_graph_dict, graph_from_canonical
from graphpilot.ml.eval_ledger import BETA_DOMAIN, GAMMA_SCALED_DOMAIN
from graphpilot.qaoa.simulator import simulate_qaoa


P2_EVAL_RECORD_TYPE = "qaoa_p2_parameter_evaluation"
P2_EVAL_SCHEMA_VERSION = "1.0.0"

REQUIRED_P2_EVAL_FIELDS = (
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
    "gamma_scaled_1",
    "beta_1",
    "gamma_scaled_2",
    "beta_2",
    "gamma_1",
    "gamma_2",
    "qaoa_p",
    "simulator_mode",
    "expected_cut",
    "total_weight",
    "simulated_normalized_expected_cut",
    "circuit_depth",
    "gate_counts",
    "execution_duration_seconds",
    "environment_versions",
    "status",
    "error_message",
)


@dataclass(frozen=True)
class P2ParameterCandidate:
    """One 4D p=2 QAOA parameter candidate in scale-normalized coordinates."""

    candidate_index: int
    candidate_id: str
    gamma_scaled_1: float
    beta_1: float
    gamma_scaled_2: float
    beta_2: float
    sampling_method: str
    sampling_seed: int


@dataclass(frozen=True)
class P2EvaluationRecord:
    """Append-only record of one genuine p=2 QAOA ideal simulator evaluation."""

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
    gamma_scaled_1: float
    beta_1: float
    gamma_scaled_2: float
    beta_2: float
    gamma_1: float
    gamma_2: float
    qaoa_p: int
    simulator_mode: str
    expected_cut: float
    total_weight: float
    simulated_normalized_expected_cut: float
    circuit_depth: int
    gate_counts: dict[str, int]
    execution_duration_seconds: float
    environment_versions: dict[str, str]
    status: str
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_sobol_p2_candidates(n_candidates: int, *, seed: int = 2026) -> list[P2ParameterCandidate]:
    """Generate deterministic 4D scrambled Sobol candidates in documented p=2 bounds."""
    if n_candidates <= 0:
        raise ValueError(f"n_candidates must be positive, got {n_candidates}.")
    sampler = qmc.Sobol(d=4, scramble=True, seed=int(seed))
    unit = sampler.random(n_candidates)

    g_low, g_high = GAMMA_SCALED_DOMAIN
    b_low, b_high = BETA_DOMAIN
    out: list[P2ParameterCandidate] = []
    for idx in range(n_candidates):
        gs1 = float(g_low + unit[idx, 0] * (g_high - g_low))
        b1 = float(b_low + unit[idx, 1] * (b_high - b_low))
        gs2 = float(g_low + unit[idx, 2] * (g_high - g_low))
        b2 = float(b_low + unit[idx, 3] * (b_high - b_low))
        out.append(
            P2ParameterCandidate(
                candidate_index=idx,
                candidate_id=f"p2_sobol_s{seed}_{idx:03d}",
                gamma_scaled_1=gs1,
                beta_1=b1,
                gamma_scaled_2=gs2,
                beta_2=b2,
                sampling_method="scrambled_sobol_4d",
                sampling_seed=int(seed),
            )
        )
    return out


def load_excluded_graph_ids(
    gate5_eval_path: str | Path = Path("data/qaoa_parameter_evaluations.jsonl"),
    gate6_manifest_path: str | Path = Path("data/gate6_benchmark/benchmark_graph_manifest.json"),
    extra_paths: Sequence[str | Path] = (),
) -> set[str]:
    """Collect all graph_id fingerprints from prior gates to enforce zero overlap."""
    excluded: set[str] = set()
    g5 = Path(gate5_eval_path)
    if g5.exists():
        with g5.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    excluded.add(str(json.loads(s)["graph_id"]))
    g6 = Path(gate6_manifest_path)
    if g6.exists():
        payload = json.loads(g6.read_text(encoding="utf-8"))
        for g in payload.get("graphs", []):
            excluded.add(str(g["graph_id"]))
    for p in extra_paths:
        path = Path(p)
        if not path.exists():
            continue
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        excluded.add(str(json.loads(s)["graph_id"]))
        elif path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            for g in payload.get("graphs", []):
                excluded.add(str(g["graph_id"]))
    return excluded


def generate_fresh_p2_graphs(
    *,
    n_per_family: int = 10,
    min_nodes: int = 8,
    max_nodes: int = 12,
    excluded_ids: set[str] | None = None,
    seed_base: int = 10000,
) -> tuple[list[GeneratedGraph], list[dict[str, Any]]]:
    """Generate unique non-empty graphs across all 6 families with zero overlap."""
    seen: set[str] = set(excluded_ids or ())
    selected: list[GeneratedGraph] = []
    exclusions: list[dict[str, Any]] = []
    node_sizes = list(range(min_nodes, max_nodes + 1))

    for fam_idx, family in enumerate(SUPPORTED_FAMILIES):
        fam_graphs: list[GeneratedGraph] = []
        attempt = 0
        while len(fam_graphs) < n_per_family:
            if attempt > 600:
                raise RuntimeError(f"Exceeded max attempts generating {n_per_family} unique {family} graphs.")
            n_nodes = node_sizes[(len(fam_graphs) + attempt) % len(node_sizes)]
            seed = seed_base + fam_idx * 1000 + attempt
            weighted = (len(fam_graphs) + attempt) % 3 != 0  # ~2/3 weighted, 1/3 unweighted
            kwargs: dict[str, Any] = {
                "weighted": weighted,
                "weight_low": 0.5,
                "weight_high": 2.5,
            }
            if family == "erdos_renyi":
                kwargs["p"] = 0.45 + 0.1 * ((attempt) % 3)
            elif family == "watts_strogatz":
                kwargs["k"] = 4 if n_nodes >= 6 else 2
                kwargs["p"] = 0.25 + 0.1 * (attempt % 3)
            elif family == "barabasi_albert":
                kwargs["m"] = 2 if n_nodes >= 5 else 1
            elif family == "random_regular":
                d = 3 if (n_nodes * 3) % 2 == 0 else 4
                kwargs["d"] = min(d, n_nodes - 1)

            attempt += 1
            try:
                gen = generate_graph(family, n_nodes=n_nodes, seed=seed, **kwargs)
            except Exception as exc:
                exclusions.append({"family": family, "seed": seed, "reason": f"generation_error: {exc}"})
                continue

            if gen.graph.n_edges == 0:
                exclusions.append({"graph_id": gen.graph_id, "family": family, "seed": seed, "reason": "no_edges"})
                continue
            if gen.graph_id in seen:
                exclusions.append({"graph_id": gen.graph_id, "family": family, "seed": seed, "reason": "duplicate_or_overlap"})
                continue

            seen.add(gen.graph_id)
            fam_graphs.append(gen)

        selected.extend(fam_graphs)

    return selected, exclusions


def _validate_p2_eval_dict(data: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_P2_EVAL_FIELDS if k not in data]
    if missing:
        raise ValueError(f"Missing required p=2 evaluation fields: {missing}")
    if data["record_type"] != P2_EVAL_RECORD_TYPE:
        raise ValueError(f"Invalid record_type: {data['record_type']!r}")
    if data["qaoa_p"] != 2 or data["simulator_mode"] != "ideal":
        raise ValueError(f"Invalid qaoa_p/mode: p={data['qaoa_p']}, mode={data['simulator_mode']}")
    for num_k in (
        "gamma_scaled_1",
        "beta_1",
        "gamma_scaled_2",
        "beta_2",
        "gamma_1",
        "gamma_2",
        "expected_cut",
        "total_weight",
        "simulated_normalized_expected_cut",
        "execution_duration_seconds",
    ):
        val = float(data[num_k])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for {num_k}: {data[num_k]!r}")
    if float(data["total_weight"]) <= 0.0:
        raise ValueError("total_weight must be > 0 for p=2 ML target records.")
    # Validate JSON finite serialization
    json.dumps(data, allow_nan=False)


class P2EvaluationLedger:
    """Append-only JSONL ledger for p=2 QAOA parameter evaluation records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: P2EvaluationRecord) -> None:
        payload = record.to_dict()
        _validate_p2_eval_dict(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")

    def read_all(self) -> list[P2EvaluationRecord]:
        if not self.path.exists():
            return []
        records: list[P2EvaluationRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                s = raw.strip()
                if not s:
                    continue
                try:
                    data = json.loads(s)
                    _validate_p2_eval_dict(data)
                except Exception as exc:
                    raise LedgerCorruptionError(f"Corrupt record at line {line_no} in {self.path}: {exc}") from exc
                records.append(P2EvaluationRecord(**data))
        return records


def evaluate_p2_candidate(
    generated: GeneratedGraph,
    descriptors: dict[str, Any],
    candidate: P2ParameterCandidate,
    *,
    env_versions: dict[str, str],
) -> P2EvaluationRecord:
    """Run the real p=2 ideal QAOA simulator on one 4D parameter candidate."""
    mean_w = float(descriptors["mean_weight"])
    gamma_1 = candidate.gamma_scaled_1 / mean_w
    gamma_2 = candidate.gamma_scaled_2 / mean_w

    sim = simulate_qaoa(
        generated.graph,
        [gamma_1, gamma_2],
        [candidate.beta_1, candidate.beta_2],
        p=2,
        mode="ideal",
        seed=None,
    )
    norm_expected = float(sim.expected_cut / sim.total_weight)

    return P2EvaluationRecord(
        schema_version=P2_EVAL_SCHEMA_VERSION,
        record_type=P2_EVAL_RECORD_TYPE,
        evaluation_id=uuid.uuid4().hex,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        graph_id=generated.graph_id,
        canonical_graph=canonical_graph_dict(generated.graph),
        graph_family=generated.family,
        graph_config=dict(generated.config),
        graph_seed=int(generated.seed),
        graph_descriptors=dict(descriptors),
        candidate_id=candidate.candidate_id,
        candidate_index=int(candidate.candidate_index),
        sampling_method=candidate.sampling_method,
        sampling_seed=int(candidate.sampling_seed),
        gamma_scaled_1=float(candidate.gamma_scaled_1),
        beta_1=float(candidate.beta_1),
        gamma_scaled_2=float(candidate.gamma_scaled_2),
        beta_2=float(candidate.beta_2),
        gamma_1=float(gamma_1),
        gamma_2=float(gamma_2),
        qaoa_p=2,
        simulator_mode="ideal",
        expected_cut=float(sim.expected_cut),
        total_weight=float(sim.total_weight),
        simulated_normalized_expected_cut=norm_expected,
        circuit_depth=int(sim.circuit_depth),
        gate_counts=dict(sim.gate_counts),
        execution_duration_seconds=float(sim.elapsed_seconds),
        environment_versions=dict(env_versions),
        status="completed",
        error_message=None,
    )


def run_p2_pilot(
    *,
    n_candidates: int = 32,
    sampling_seed: int = 20260,
    seed_base: int = 90000,
) -> dict[str, Any]:
    """Execute the Gate 10 Part D runtime pilot: 6 fresh graphs x 32 candidates."""
    excluded = load_excluded_graph_ids()
    graphs, _ = generate_fresh_p2_graphs(
        n_per_family=1,
        min_nodes=8,
        max_nodes=12,
        excluded_ids=excluded,
        seed_base=seed_base,
    )
    candidates = generate_sobol_p2_candidates(n_candidates, seed=sampling_seed)
    env_versions = current_environment_versions()
    env_versions["graphpilot"] = GRAPHPILOT_VERSION

    t0 = time.perf_counter()
    depths: list[int] = []
    gate_totals: list[int] = []
    sim_durations: list[float] = []
    for gen in graphs:
        desc = extract_descriptors(gen.graph).to_dict()
        for cand in candidates:
            rec = evaluate_p2_candidate(gen, desc, cand, env_versions=env_versions)
            depths.append(rec.circuit_depth)
            gate_totals.append(sum(rec.gate_counts.values()))
            sim_durations.append(rec.execution_duration_seconds)

    total_wall = time.perf_counter() - t0
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
    n_evals = len(graphs) * len(candidates)

    return {
        "n_graphs": len(graphs),
        "n_candidates_per_graph": len(candidates),
        "n_evaluations": n_evals,
        "total_wall_seconds": round(total_wall, 4),
        "mean_sim_seconds": round(sum(sim_durations) / len(sim_durations), 6),
        "mean_wall_per_candidate_seconds": round(total_wall / n_evals, 6),
        "estimated_7680_wall_seconds": round((total_wall / n_evals) * 7680, 2),
        "min_depth": min(depths),
        "max_depth": max(depths),
        "min_total_gates": min(gate_totals),
        "max_total_gates": max(gate_totals),
        "peak_rss_mb": round(peak_mb, 2),
    }


def generate_full_p2_dataset(
    *,
    ledger_path: str | Path = Path("data/qaoa_p2_parameter_evaluations.jsonl"),
    manifest_path: str | Path = Path("data/p2_dataset_manifest.json"),
    n_per_family: int = 10,
    n_candidates: int = 128,
    sampling_seed: int = 2026,
    seed_base: int = 10000,
) -> dict[str, Any]:
    """Generate the full Gate 10 p=2 dataset (60 unique graphs x 128 Sobol candidates = 7,680 evals)."""
    ledger_file = Path(ledger_path)
    if ledger_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing p=2 ledger: {ledger_file}")

    excluded = load_excluded_graph_ids()
    graphs, exclusions = generate_fresh_p2_graphs(
        n_per_family=n_per_family,
        min_nodes=8,
        max_nodes=12,
        excluded_ids=excluded,
        seed_base=seed_base,
    )
    candidates = generate_sobol_p2_candidates(n_candidates, seed=sampling_seed)
    env_versions = current_environment_versions()
    env_versions["graphpilot"] = GRAPHPILOT_VERSION
    ledger = P2EvaluationLedger(ledger_file)

    t0 = time.perf_counter()
    node_dist: dict[str, int] = {}
    fam_dist: dict[str, int] = {}
    graph_ids: list[str] = []

    for gen in graphs:
        graph_ids.append(gen.graph_id)
        node_dist[str(gen.graph.n_nodes)] = node_dist.get(str(gen.graph.n_nodes), 0) + 1
        fam_dist[gen.family] = fam_dist.get(gen.family, 0) + 1
        desc = extract_descriptors(gen.graph).to_dict()
        for cand in candidates:
            rec = evaluate_p2_candidate(gen, desc, cand, env_versions=env_versions)
            ledger.append(rec)

    elapsed = time.perf_counter() - t0
    manifest = {
        "schema_version": P2_EVAL_SCHEMA_VERSION,
        "qaoa_p": 2,
        "simulator_mode": "ideal",
        "n_unique_graphs": len(graphs),
        "n_candidates_per_graph": len(candidates),
        "n_evaluations": len(graphs) * len(candidates),
        "sampling_method": "scrambled_sobol_4d",
        "sampling_seed": int(sampling_seed),
        "parameter_bounds": {
            "gamma_scaled_1": list(GAMMA_SCALED_DOMAIN),
            "beta_1": list(BETA_DOMAIN),
            "gamma_scaled_2": list(GAMMA_SCALED_DOMAIN),
            "beta_2": list(BETA_DOMAIN),
        },
        "family_counts": fam_dist,
        "node_size_counts": node_dist,
        "excluded_attempts_count": len(exclusions),
        "overlap_with_gate5_or_gate6": 0,
        "generation_wall_seconds": round(elapsed, 3),
        "graph_ids": graph_ids,
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
