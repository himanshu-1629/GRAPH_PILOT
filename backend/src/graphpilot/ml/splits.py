"""Deterministic, leakage-free graph-level train/validation/test splits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from graphpilot.ml.eval_ledger import ParameterEvaluationRecord


@dataclass(frozen=True)
class GraphSplitManifest:
    """Deterministic split manifest grouped strictly by unique ``graph_id``."""

    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    train_graph_ids: list[str]
    val_graph_ids: list[str]
    test_graph_ids: list[str]
    family_distribution: dict[str, dict[str, int]]
    node_size_distribution: dict[str, dict[str, int]]

    def verify_disjoint(self) -> None:
        s_tr = set(self.train_graph_ids)
        s_va = set(self.val_graph_ids)
        s_te = set(self.test_graph_ids)
        if s_tr & s_va:
            raise RuntimeError(f"Leakage: train and validation share graph_ids: {s_tr & s_va}")
        if s_tr & s_te:
            raise RuntimeError(f"Leakage: train and test share graph_ids: {s_tr & s_te}")
        if s_va & s_te:
            raise RuntimeError(f"Leakage: validation and test share graph_ids: {s_va & s_te}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "GraphSplitManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        manifest = cls(**data)
        manifest.verify_disjoint()
        return manifest


def create_graph_splits(
    records: Sequence[ParameterEvaluationRecord],
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> GraphSplitManifest:
    """Split unique ``graph_id`` entries into train/val/test stratified by ``graph_family``."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError(f"Invalid split ratios: train={train_ratio}, val={val_ratio}")

    graph_meta: dict[str, tuple[str, int]] = {}
    for rec in records:
        meta = (rec.graph_family, int(rec.graph_descriptors["n_nodes"]))
        if rec.graph_id in graph_meta and graph_meta[rec.graph_id] != meta:
            raise ValueError(f"Inconsistent metadata for graph_id {rec.graph_id}")
        graph_meta[rec.graph_id] = meta

    by_family: dict[str, list[str]] = {}
    for gid in sorted(graph_meta.keys()):
        fam, _ = graph_meta[gid]
        by_family.setdefault(fam, []).append(gid)

    rng = np.random.default_rng(int(seed))
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for fam in sorted(by_family.keys()):
        gids = list(by_family[fam])
        rng.shuffle(gids)
        n = len(gids)
        if n < 3:
            raise ValueError(f"Family '{fam}' has only {n} unique graphs; need at least 3 for train/val/test split.")
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        n_train = n - n_val - n_test

        train_ids.extend(gids[:n_train])
        val_ids.extend(gids[n_train : n_train + n_val])
        test_ids.extend(gids[n_train + n_val :])

    train_ids.sort()
    val_ids.sort()
    test_ids.sort()

    def _counts(ids: list[str]) -> tuple[dict[str, int], dict[str, int]]:
        fc: dict[str, int] = {}
        nc: dict[str, int] = {}
        for gid in ids:
            fam, n_nodes = graph_meta[gid]
            fc[fam] = fc.get(fam, 0) + 1
            key = str(n_nodes)
            nc[key] = nc.get(key, 0) + 1
        return dict(sorted(fc.items())), dict(sorted(nc.items(), key=lambda kv: int(kv[0])))

    tr_f, tr_n = _counts(train_ids)
    va_f, va_n = _counts(val_ids)
    te_f, te_n = _counts(test_ids)

    manifest = GraphSplitManifest(
        seed=int(seed),
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        test_ratio=float(round(1.0 - train_ratio - val_ratio, 6)),
        train_graph_ids=train_ids,
        val_graph_ids=val_ids,
        test_graph_ids=test_ids,
        family_distribution={"train": tr_f, "val": va_f, "test": te_f},
        node_size_distribution={"train": tr_n, "val": va_n, "test": te_n},
    )
    manifest.verify_disjoint()
    return manifest


def partition_records_by_split(
    records: Sequence[ParameterEvaluationRecord],
    manifest: GraphSplitManifest,
) -> tuple[list[ParameterEvaluationRecord], list[ParameterEvaluationRecord], list[ParameterEvaluationRecord]]:
    """Assign every record strictly to train, validation, or test based on ``graph_id``."""
    manifest.verify_disjoint()
    s_tr = set(manifest.train_graph_ids)
    s_va = set(manifest.val_graph_ids)
    s_te = set(manifest.test_graph_ids)

    tr: list[ParameterEvaluationRecord] = []
    va: list[ParameterEvaluationRecord] = []
    te: list[ParameterEvaluationRecord] = []

    for rec in records:
        if rec.graph_id in s_tr:
            tr.append(rec)
        elif rec.graph_id in s_va:
            va.append(rec)
        elif rec.graph_id in s_te:
            te.append(rec)
        else:
            raise ValueError(f"Record graph_id {rec.graph_id} not found in split manifest.")
    return tr, va, te
