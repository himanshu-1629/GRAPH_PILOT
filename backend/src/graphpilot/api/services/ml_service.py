"""Frozen ML candidate-ranking service reusing Gate 5 features & Gate 6 matrix helper."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from graphpilot.api.schemas.ml import (
    RankCandidatesRequest,
    RankCandidatesResponse,
    RankedCandidateItem,
)
from graphpilot.api.services.graph_service import build_graph_from_input
from graphpilot.benchmark.methods import _build_candidate_feature_matrix
from graphpilot.data.descriptors import extract_descriptors
from graphpilot.data.serialization import graph_fingerprint
from graphpilot.ml.eval_ledger import ParameterCandidate


class ModelUnavailableError(RuntimeError):
    """Raised when the frozen ML model failed verification or failed to load."""


def rank_candidates_service(
    req: RankCandidatesRequest,
    *,
    model: Any | None,
    model_name: str | None,
    model_sha256: str | None,
    ml_diagnostic: str | None,
) -> RankCandidatesResponse:
    if model is None or model_name is None or model_sha256 is None:
        raise ModelUnavailableError(ml_diagnostic or "Frozen ML model is not available.")

    spec = build_graph_from_input(req.graph)
    if spec.n_edges == 0:
        raise ValueError("Cannot rank QAOA parameters for an edge-less graph (mean_weight is undefined).")

    desc = extract_descriptors(spec).to_dict()
    mean_weight = float(desc["mean_weight"])

    candidates: list[ParameterCandidate] = []
    for idx, c in enumerate(req.candidates):
        cid = c.candidate_id if c.candidate_id else f"cand_{idx:04d}"
        candidates.append(
            ParameterCandidate(
                candidate_index=idx,
                candidate_id=cid,
                gamma_scaled=float(c.gamma_scaled),
                beta=float(c.beta),
            )
        )

    t0 = time.perf_counter()
    # Reuse the exact Gate 5 feature schema via the verified Gate 6 helper
    X = _build_candidate_feature_matrix(req.graph_family, desc, candidates)
    preds = np.asarray(model.predict(X), dtype=float)
    order = np.argsort(-preds, kind="mergesort")
    elapsed = time.perf_counter() - t0

    ranked_items: list[RankedCandidateItem] = []
    for rank, idx in enumerate(order, start=1):
        cand = candidates[int(idx)]
        gamma = cand.gamma_scaled / mean_weight
        ranked_items.append(
            RankedCandidateItem(
                rank=rank,
                candidate_index=cand.candidate_index,
                candidate_id=cand.candidate_id,
                gamma_scaled=cand.gamma_scaled,
                gamma=float(gamma),
                beta=cand.beta,
                predicted_normalized_expected_cut=float(preds[int(idx)]),
            )
        )

    return RankCandidatesResponse(
        model_name=model_name,
        model_sha256=model_sha256,
        graph_id=graph_fingerprint(spec),
        graph_family=req.graph_family,
        n_candidates=len(ranked_items),
        inference_duration_seconds=float(elapsed),
        ranked_candidates=ranked_items,
    )
