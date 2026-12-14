"""Frozen ML candidate-ranking service for p=1 (Gate 5) and p=2 (Gate 10)."""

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
from graphpilot.ml.p2_dataset import P2ParameterCandidate
from graphpilot.ml.p2_training import build_p2_candidate_feature_matrix


class ModelUnavailableError(RuntimeError):
    """Raised when the frozen ML model failed verification or failed to load."""


def rank_candidates_service(
    req: RankCandidatesRequest,
    *,
    model: Any | None,
    model_name: str | None,
    model_sha256: str | None,
    ml_diagnostic: str | None,
    model_p2: Any | None = None,
    model_p2_name: str | None = None,
    model_p2_sha256: str | None = None,
    ml_p2_diagnostic: str | None = None,
) -> RankCandidatesResponse:
    spec = build_graph_from_input(req.graph)
    if spec.n_edges == 0:
        raise ValueError("Cannot rank QAOA parameters for an edge-less graph (mean_weight is undefined).")

    desc = extract_descriptors(spec).to_dict()
    mean_weight = float(desc["mean_weight"])

    if req.p == 1:
        if model is None or model_name is None or model_sha256 is None:
            raise ModelUnavailableError(ml_diagnostic or "Frozen p=1 ML model is not available.")
        candidates_p1: list[ParameterCandidate] = []
        for idx, c in enumerate(req.candidates):
            if c.gamma_scaled_2 is not None or c.beta_2 is not None:
                raise ValueError("gamma_scaled_2 and beta_2 must be omitted when p=1.")
            cid = c.candidate_id if c.candidate_id else f"cand_{idx:04d}"
            candidates_p1.append(
                ParameterCandidate(
                    candidate_index=idx,
                    candidate_id=cid,
                    gamma_scaled=float(c.gamma_scaled),
                    beta=float(c.beta),
                )
            )
        t0 = time.perf_counter()
        X = _build_candidate_feature_matrix(req.graph_family, desc, candidates_p1)
        preds = np.asarray(model.predict(X), dtype=float)
        order = np.argsort(-preds, kind="mergesort")
        elapsed = time.perf_counter() - t0
        ranked_items = [
            RankedCandidateItem(
                rank=rank,
                candidate_index=candidates_p1[int(idx)].candidate_index,
                candidate_id=candidates_p1[int(idx)].candidate_id,
                gamma_scaled=candidates_p1[int(idx)].gamma_scaled,
                gamma=float(candidates_p1[int(idx)].gamma_scaled / mean_weight),
                beta=candidates_p1[int(idx)].beta,
                predicted_normalized_expected_cut=float(preds[int(idx)]),
            )
            for rank, idx in enumerate(order, start=1)
        ]
        return RankCandidatesResponse(
            qaoa_p=1,
            model_name=model_name,
            model_sha256=model_sha256,
            graph_id=graph_fingerprint(spec),
            graph_family=req.graph_family,
            n_candidates=len(ranked_items),
            inference_duration_seconds=float(elapsed),
            ranked_candidates=ranked_items,
        )

    # p == 2
    if model_p2 is None or model_p2_name is None or model_p2_sha256 is None:
        raise ModelUnavailableError(ml_p2_diagnostic or "Frozen p=2 ML model is not available.")

    candidates_p2: list[P2ParameterCandidate] = []
    for idx, c in enumerate(req.candidates):
        if c.gamma_scaled_2 is None or c.beta_2 is None:
            raise ValueError("gamma_scaled_2 and beta_2 are required when p=2.")
        cid = c.candidate_id if c.candidate_id else f"cand_p2_{idx:04d}"
        candidates_p2.append(
            P2ParameterCandidate(
                candidate_index=idx,
                candidate_id=cid,
                gamma_scaled_1=float(c.gamma_scaled),
                beta_1=float(c.beta),
                gamma_scaled_2=float(c.gamma_scaled_2),
                beta_2=float(c.beta_2),
                sampling_method="api_request",
                sampling_seed=0,
            )
        )

    t0 = time.perf_counter()
    X = build_p2_candidate_feature_matrix(req.graph_family, desc, candidates_p2)
    preds = np.asarray(model_p2.predict(X), dtype=float)
    order = np.argsort(-preds, kind="mergesort")
    elapsed = time.perf_counter() - t0
    ranked_items = [
        RankedCandidateItem(
            rank=rank,
            candidate_index=candidates_p2[int(idx)].candidate_index,
            candidate_id=candidates_p2[int(idx)].candidate_id,
            gamma_scaled=candidates_p2[int(idx)].gamma_scaled_1,
            gamma=float(candidates_p2[int(idx)].gamma_scaled_1 / mean_weight),
            beta=candidates_p2[int(idx)].beta_1,
            gamma_scaled_2=candidates_p2[int(idx)].gamma_scaled_2,
            gamma_2=float(candidates_p2[int(idx)].gamma_scaled_2 / mean_weight),
            beta_2=candidates_p2[int(idx)].beta_2,
            predicted_normalized_expected_cut=float(preds[int(idx)]),
        )
        for rank, idx in enumerate(order, start=1)
    ]
    return RankCandidatesResponse(
        qaoa_p=2,
        model_name=model_p2_name,
        model_sha256=model_p2_sha256,
        graph_id=graph_fingerprint(spec),
        graph_family=req.graph_family,
        n_candidates=len(ranked_items),
        inference_duration_seconds=float(elapsed),
        ranked_candidates=ranked_items,
    )
