"""Gate 5 ML intelligence engine (offline surrogate learning & evaluation)."""

from graphpilot.ml.eval_ledger import (
    EVAL_RECORD_TYPE,
    EVAL_SCHEMA_VERSION,
    ParameterEvaluationLedger,
    ParameterEvaluationRecord,
    generate_parameter_dataset,
    generate_sobol_candidates,
)
from graphpilot.ml.features import (
    CATEGORICAL_FEATURES,
    FORBIDDEN_LEAKAGE_FIELDS,
    NUMERIC_FEATURES,
    TARGET_FIELD,
    build_feature_matrix,
    validate_dataset_records,
)
from graphpilot.ml.splits import GraphSplitManifest, create_graph_splits

__all__ = [
    "CATEGORICAL_FEATURES",
    "EVAL_RECORD_TYPE",
    "EVAL_SCHEMA_VERSION",
    "FORBIDDEN_LEAKAGE_FIELDS",
    "NUMERIC_FEATURES",
    "TARGET_FIELD",
    "GraphSplitManifest",
    "ParameterEvaluationLedger",
    "ParameterEvaluationRecord",
    "build_feature_matrix",
    "create_graph_splits",
    "generate_parameter_dataset",
    "generate_sobol_candidates",
    "validate_dataset_records",
]
