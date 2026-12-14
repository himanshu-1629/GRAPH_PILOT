"""Typed Pydantic v2 configuration and repository-relative paths for the GraphPilot API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


API_VERSION = "1.0.0"
PROJECT_NAME = "GraphPilot API"

# Controlled repository root (backend/src/graphpilot/api/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[4]

FROZEN_MODEL_NAME = "extra_trees"
FROZEN_MODEL_PATH = REPO_ROOT / "data" / "ml_artifacts" / "models" / "extra_trees.joblib"
FROZEN_MODEL_SHA256 = "48ae449cb17c621ee1bb36fd6ea987ebdd5f7c3fa7476d2da54a780cc65cba6b"

FROZEN_P2_MODEL_NAME = "extra_trees_p2"
FROZEN_P2_MODEL_PATH = REPO_ROOT / "data" / "ml_p2_artifacts" / "models" / "extra_trees_p2.joblib"
FROZEN_P2_MODEL_SHA256 = "8293caa7dd4e9a9275a413a3f38f33caa06162d2193881674434027d8f687475"

GATE5_REPORT_PATH = REPO_ROOT / "data" / "ml_artifacts" / "evaluation_report.json"
GATE5_MANIFEST_PATH = REPO_ROOT / "data" / "dataset_manifest.json"
GATE6_AGGREGATED_PATH = REPO_ROOT / "data" / "gate6_benchmark" / "aggregated_results.json"

ALLOWED_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)

# Resource limits
MAX_API_NODES = 12
MIN_SAMPLED_SHOTS = 128
MAX_SAMPLED_SHOTS = 8192
MIN_OPTIMIZER_MAXITER = 1
MAX_OPTIMIZER_MAXITER = 100
MAX_ML_CANDIDATES = 256


@dataclass(frozen=True)
class ApiSettings:
    """Runtime settings for app factory (overridable cleanly in tests)."""

    model_path: Path = FROZEN_MODEL_PATH
    expected_model_sha256: str = FROZEN_MODEL_SHA256
    expected_model_name: str = FROZEN_MODEL_NAME
    p2_model_path: Path = FROZEN_P2_MODEL_PATH
    expected_p2_model_sha256: str = FROZEN_P2_MODEL_SHA256
    expected_p2_model_name: str = FROZEN_P2_MODEL_NAME
    gate5_report_path: Path = GATE5_REPORT_PATH
    gate5_manifest_path: Path = GATE5_MANIFEST_PATH
    gate6_aggregated_path: Path = GATE6_AGGREGATED_PATH
    cors_origins: tuple[str, ...] = ALLOWED_CORS_ORIGINS
