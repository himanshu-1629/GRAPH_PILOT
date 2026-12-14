"""FastAPI lifespan initialization: checksum-verified frozen ML model loading."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
from typing import Any, AsyncIterator

from fastapi import FastAPI
import joblib
import sklearn

from graphpilot.api.config import ApiSettings
from graphpilot.ml.p2_training import load_p2_model_artifact


@dataclass
class AppRuntimeState:
    settings: ApiSettings
    ml_ready: bool
    model: Any | None
    model_name: str | None
    model_sha256: str | None
    ml_diagnostic: str | None
    gate5_training_summary: dict[str, object] | None
    ml_p2_ready: bool = False
    model_p2: Any | None = None
    model_p2_name: str | None = None
    model_p2_sha256: str | None = None
    ml_p2_diagnostic: str | None = None


def _compute_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_runtime_state(settings: ApiSettings) -> AppRuntimeState:
    gate5_summary: dict[str, object] | None = None
    if settings.gate5_manifest_path.exists():
        m = json.loads(settings.gate5_manifest_path.read_text(encoding="utf-8"))
        gate5_summary = {
            "n_unique_graphs": m.get("n_unique_graphs"),
            "n_evaluations": m.get("n_evaluations_written"),
            "family_counts": m.get("family_counts"),
            "simulator": m.get("simulator"),
        }

    model_path = settings.model_path
    if not model_path.exists():
        return AppRuntimeState(
            settings=settings,
            ml_ready=False,
            model=None,
            model_name=None,
            model_sha256=None,
            ml_diagnostic="Frozen ML model artifact is missing.",
            gate5_training_summary=gate5_summary,
        )

    actual_sha = _compute_sha256(model_path)
    if actual_sha != settings.expected_model_sha256:
        return AppRuntimeState(
            settings=settings,
            ml_ready=False,
            model=None,
            model_name=None,
            model_sha256=None,
            ml_diagnostic="Frozen ML model checksum mismatch; artifact was NOT loaded.",
            gate5_training_summary=gate5_summary,
        )

    # Verify runtime scikit-learn/joblib match artifact training environment when present
    if settings.gate5_report_path.exists():
        rep = json.loads(settings.gate5_report_path.read_text(encoding="utf-8"))
        env = rep.get("environment_versions", {})
        expected_sk = env.get("scikit_learn")
        expected_jb = env.get("joblib")
        if expected_sk and expected_sk != str(sklearn.__version__):
            return AppRuntimeState(
                settings=settings,
                ml_ready=False,
                model=None,
                model_name=None,
                model_sha256=None,
                ml_diagnostic="Installed scikit-learn version does not match frozen model environment.",
                gate5_training_summary=gate5_summary,
            )
        if expected_jb and expected_jb != str(joblib.__version__):
            return AppRuntimeState(
                settings=settings,
                ml_ready=False,
                model=None,
                model_name=None,
                model_sha256=None,
                ml_diagnostic="Installed joblib version does not match frozen model environment.",
                gate5_training_summary=gate5_summary,
            )

    try:
        model = joblib.load(model_path)
    except Exception:
        return AppRuntimeState(
            settings=settings,
            ml_ready=False,
            model=None,
            model_name=None,
            model_sha256=None,
            ml_diagnostic="Frozen ML model failed to deserialize.",
            gate5_training_summary=gate5_summary,
        )

    p2_ready, p2_model, p2_name, p2_sha, p2_diag = _load_p2_state(settings)
    return AppRuntimeState(
        settings=settings,
        ml_ready=True,
        model=model,
        model_name=settings.expected_model_name,
        model_sha256=actual_sha,
        ml_diagnostic=None,
        gate5_training_summary=gate5_summary,
        ml_p2_ready=p2_ready,
        model_p2=p2_model,
        model_p2_name=p2_name,
        model_p2_sha256=p2_sha,
        ml_p2_diagnostic=p2_diag,
    )


def _load_p2_state(settings: ApiSettings) -> tuple[bool, Any | None, str | None, str | None, str | None]:
    p2_path = settings.p2_model_path
    if not p2_path.exists():
        return False, None, None, None, "Frozen p=2 ML model artifact is missing."
    actual_sha = _compute_sha256(p2_path)
    if actual_sha != settings.expected_p2_model_sha256:
        return False, None, None, None, "Frozen p=2 ML model checksum mismatch; artifact was NOT loaded."
    try:
        artifact = load_p2_model_artifact(p2_path)
    except Exception as exc:
        return False, None, None, None, f"Frozen p=2 ML model rejected: {exc}"
    return True, artifact["pipeline"], settings.expected_p2_model_name, actual_sha, None


def build_lifespan(settings: ApiSettings):
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = load_verified_runtime_state(settings)
        yield

    return lifespan
