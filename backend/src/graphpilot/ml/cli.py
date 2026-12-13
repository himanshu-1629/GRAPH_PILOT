"""Reproducible CLI for Gate 5 dataset generation, validation, splitting, training, and reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from graphpilot.ml.eval_ledger import ParameterEvaluationLedger, generate_parameter_dataset
from graphpilot.ml.features import validate_dataset_records
from graphpilot.ml.splits import GraphSplitManifest, create_graph_splits
from graphpilot.ml.training import train_and_evaluate


DEFAULT_DATA_DIR = Path("data")
DEFAULT_LEDGER = DEFAULT_DATA_DIR / "qaoa_parameter_evaluations.jsonl"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "dataset_manifest.json"
DEFAULT_SPLITS = DEFAULT_DATA_DIR / "graph_splits.json"
DEFAULT_ARTIFACTS = DEFAULT_DATA_DIR / "ml_artifacts"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m graphpilot.ml.cli",
        description="GraphPilot Gate 5 — Offline ML Surrogate Pipeline CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-dataset", help="Generate real ideal QAOA p=1 parameter evaluations.")
    gen.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    gen.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    gen.add_argument("--graphs-per-family", type=int, default=10)
    gen.add_argument("--candidates", type=int, default=32)
    gen.add_argument("--graph-seed-base", type=int, default=1000)
    gen.add_argument("--candidate-seed", type=int, default=42)

    val = sub.add_parser("validate-dataset", help="Validate JSONL parameter evaluation ledger.")
    val.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    val.add_argument("--expected-candidates", type=int, default=None)

    spl = sub.add_parser("create-splits", help="Create deterministic graph-level train/val/test splits.")
    spl.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    spl.add_argument("--splits", default=str(DEFAULT_SPLITS))
    spl.add_argument("--seed", type=int, default=42)
    spl.add_argument("--train-ratio", type=float, default=0.70)
    spl.add_argument("--val-ratio", type=float, default=0.15)

    trn = sub.add_parser("train", help="Train models, select on validation, evaluate once on test.")
    trn.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    trn.add_argument("--splits", default=str(DEFAULT_SPLITS))
    trn.add_argument("--output-dir", default=str(DEFAULT_ARTIFACTS))
    trn.add_argument("--seed", type=int, default=42)

    rep = sub.add_parser("report", help="Print a concise comparison report from evaluation_report.json.")
    rep.add_argument("--report", default=str(DEFAULT_ARTIFACTS / "evaluation_report.json"))
    return parser


def _print_report(report: dict) -> None:
    print("=== GraphPilot Gate 5 — Offline ML Surrogate Evaluation Report ===")
    sc = report["split_counts"]
    print(
        f"Splits: train={sc['train_graphs']} graphs ({sc['train_rows']} rows) | "
        f"val={sc['val_graphs']} graphs ({sc['val_rows']} rows) | "
        f"test={sc['test_graphs']} graphs ({sc['test_rows']} rows)"
    )
    print(f"Selected model (by {report['selection_criterion']}): {report['selected_model']}")
    print()
    for split_name, key in (("Validation", "validation_metrics"), ("Test", "test_metrics")):
        print(f"--- {split_name} Metrics ---")
        for model_name, m in report[key].items():
            r2_str = "N/A" if m["r2"] is None else f"{m['r2']:.4f}"
            sp_str = "N/A" if m["spearman_overall"] is None else f"{m['spearman_overall']:.4f}"
            pg_str = "N/A" if m["mean_per_graph_spearman"] is None else f"{m['mean_per_graph_spearman']:.4f}"
            print(
                f"  {model_name:14s} | MAE={m['mae']:.4f} | RMSE={m['rmse']:.4f} | "
                f"R2={r2_str} | Spearman={sp_str} | PerGraphRho={pg_str} | "
                f"Top1Regret={m['top1_regret_mean']:.4f} | Top5Regret={m['top5_regret_mean']:.4f} | "
                f"Hit@1={m['best_in_top1_rate']:.2%} | Hit@5={m['best_in_top5_rate']:.2%}"
            )
        print()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-dataset":
        manifest = generate_parameter_dataset(
            args.ledger,
            args.manifest,
            graphs_per_family=args.graphs_per_family,
            n_candidates=args.candidates,
            graph_seed_base=args.graph_seed_base,
            candidate_seed=args.candidate_seed,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0

    if args.command == "validate-dataset":
        records = ParameterEvaluationLedger(args.ledger).read_all()
        summary = validate_dataset_records(
            records,
            expected_candidates_per_graph=args.expected_candidates,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "create-splits":
        records = ParameterEvaluationLedger(args.ledger).read_all()
        manifest = create_graph_splits(
            records,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )
        manifest.save(args.splits)
        print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
        return 0

    if args.command == "train":
        records = ParameterEvaluationLedger(args.ledger).read_all()
        validate_dataset_records(records)
        split_manifest = GraphSplitManifest.load(args.splits)
        report = train_and_evaluate(records, split_manifest, args.output_dir, seed=args.seed)
        _print_report(report)
        return 0

    if args.command == "report":
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        _print_report(report)
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
