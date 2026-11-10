from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from slowdos_rbf.config import apply_smoke_overrides, load_config
from slowdos_rbf.doctor import doctor_report
from slowdos_rbf.io import ensure_dir, write_json


Command = Callable[[argparse.Namespace], dict[str, Any] | int]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        result = args.func(args)
        if isinstance(result, int):
            return result
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        if args.command == "doctor":
            return 0 if result["healthy"] else 1
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slowdos-rbf")
    parser.add_argument("--config", default="configs/jcp_rbf.yaml")
    subparsers = parser.add_subparsers(dest="command")

    _add_simple(subparsers, "doctor", cmd_doctor)
    _add_simple(subparsers, "prepare-data", cmd_prepare_data, smoke=True)
    _add_simple(subparsers, "train-autoencoder", cmd_train_autoencoder, smoke=True)
    _add_simple(subparsers, "train-classifiers", cmd_train_classifiers, smoke=True)
    _add_simple(subparsers, "run-cross-validation", cmd_run_cross_validation, smoke=True)
    _add_simple(subparsers, "run-sensitivity", cmd_run_sensitivity, smoke=True)
    _add_simple(subparsers, "benchmark-runtime", cmd_benchmark_runtime, smoke=True)
    _add_simple(subparsers, "build-report", cmd_build_report, smoke=True)
    _add_simple(subparsers, "run-all", cmd_run_all, smoke=True)

    cross = subparsers.add_parser(
        "cross-evaluate",
        help="Cross-dataset 4-way generalization matrix between two trained domains.",
    )
    cross.add_argument("--config-a", default="configs/jcp_rbf.yaml")
    cross.add_argument("--config-b", default="configs/cicids2018_rbf.yaml")
    cross.add_argument("--out", default="artifacts/runs/cross-eval")
    cross.add_argument("--no-figures", action="store_true")
    cross.set_defaults(func=cmd_cross_evaluate)

    combined = subparsers.add_parser(
        "evaluate-combined",
        help="Combined-domain robustness ablation (worst-domain macro-F1) for RQ3.",
    )
    combined.add_argument("--config", default="configs/cicids2017_2018_combined.yaml")
    combined.add_argument("--no-figures", action="store_true")
    combined.set_defaults(func=cmd_evaluate_combined)

    edge = subparsers.add_parser(
        "train-edge",
        help="Train + evaluate the tiered edge->cloud slow-DoS cascade on one domain.",
    )
    edge.add_argument("--config", default=argparse.SUPPRESS)
    edge.add_argument("--cloud-model", default="RandomForest", choices=MODEL_NAMES)
    edge.add_argument("--no-figures", action="store_true")
    edge.add_argument("--smoke", action="store_true")
    edge.set_defaults(func=cmd_train_edge)

    edge_bench = subparsers.add_parser(
        "benchmark-edge",
        help="Profile edge vs cloud stage cost (latency, model size) with a device sweep.",
    )
    edge_bench.add_argument("--config", default=argparse.SUPPRESS)
    edge_bench.add_argument("--cloud-model", default="RandomForest", choices=MODEL_NAMES)
    edge_bench.add_argument(
        "--devices",
        default="cpu",
        help="Comma-separated device sweep, e.g. 'cpu' or 'cpu,cuda'. CPU = edge proxy.",
    )
    edge_bench.add_argument("--no-figures", action="store_true")
    edge_bench.add_argument("--smoke", action="store_true")
    edge_bench.set_defaults(func=cmd_benchmark_edge)
    return parser


MODEL_NAMES = ["RBFNN", "RandomForest", "LightGBM"]


def _add_simple(
    subparsers: argparse._SubParsersAction,
    name: str,
    func: Command,
    smoke: bool = False,
) -> None:
    command = subparsers.add_parser(name)
    command.add_argument("--config", default=argparse.SUPPRESS)
    command.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip SVG figure rendering (numeric artifacts still produced).",
    )
    if smoke:
        command.add_argument("--smoke", action="store_true", help="Use a small, fast validation profile.")
    command.set_defaults(func=func)


def _load(args: argparse.Namespace, allow_smoke: bool = False):
    from slowdos_rbf.plots import set_figures_enabled

    config = load_config(Path(args.config))
    if allow_smoke and getattr(args, "smoke", False):
        apply_smoke_overrides(config)
    if getattr(args, "no_figures", False):
        config.make_figures = False
    set_figures_enabled(config.make_figures)
    for path in (
        config.paths.data_dir,
        config.paths.figures_dir,
        config.paths.tables_dir,
        config.paths.models_dir,
        config.paths.reports_dir,
    ):
        ensure_dir(path)
    write_json(config.paths.run_dir / "config_snapshot.json", config.as_dict())
    return config


def cmd_doctor(args: argparse.Namespace):
    # Diagnostics must not overwrite a historical run's config snapshot.
    return doctor_report(load_config(Path(args.config)))


def cmd_prepare_data(args: argparse.Namespace):
    from slowdos_rbf.data import prepare_data

    return prepare_data(_load(args, allow_smoke=True), smoke=getattr(args, "smoke", False))


def cmd_train_autoencoder(args: argparse.Namespace):
    from slowdos_rbf.autoencoder import train_autoencoder

    return train_autoencoder(_load(args, allow_smoke=True))


def cmd_train_classifiers(args: argparse.Namespace):
    from slowdos_rbf.classifiers import train_classifiers

    return train_classifiers(_load(args, allow_smoke=True))


def cmd_run_cross_validation(args: argparse.Namespace):
    from slowdos_rbf.experiments import run_cross_validation

    return run_cross_validation(_load(args, allow_smoke=True))


def cmd_run_sensitivity(args: argparse.Namespace):
    from slowdos_rbf.experiments import run_sensitivity

    return run_sensitivity(_load(args, allow_smoke=True))


def cmd_benchmark_runtime(args: argparse.Namespace):
    from slowdos_rbf.benchmark import benchmark_runtime

    return benchmark_runtime(_load(args, allow_smoke=True))


def cmd_build_report(args: argparse.Namespace):
    from slowdos_rbf.report import build_report

    return build_report(_load(args, allow_smoke=True))


def cmd_cross_evaluate(args: argparse.Namespace):
    from slowdos_rbf.crosseval import run_cross_evaluation

    return run_cross_evaluation(
        args.config_a,
        args.config_b,
        args.out,
        make_figures=not getattr(args, "no_figures", False),
    )


def cmd_evaluate_combined(args: argparse.Namespace):
    from slowdos_rbf.combined import run_combined_evaluation

    return run_combined_evaluation(
        args.config,
        make_figures=not getattr(args, "no_figures", False),
    )


def cmd_train_edge(args: argparse.Namespace):
    from slowdos_rbf.edge import train_edge_cascade

    return train_edge_cascade(_load(args, allow_smoke=True), cloud_model=args.cloud_model)


def cmd_benchmark_edge(args: argparse.Namespace):
    from slowdos_rbf.edge import benchmark_edge

    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    return benchmark_edge(_load(args, allow_smoke=True), cloud_model=args.cloud_model, devices=devices)


def cmd_run_all(args: argparse.Namespace):
    from slowdos_rbf.autoencoder import train_autoencoder
    from slowdos_rbf.benchmark import benchmark_runtime
    from slowdos_rbf.classifiers import train_classifiers
    from slowdos_rbf.data import prepare_data
    from slowdos_rbf.experiments import run_cross_validation, run_sensitivity
    from slowdos_rbf.report import build_report

    config = _load(args, allow_smoke=True)
    smoke = getattr(args, "smoke", False)
    results = {
        "prepare_data": prepare_data(config, smoke=smoke),
        "autoencoder": train_autoencoder(config),
        "classifiers": train_classifiers(config),
        "cross_validation": run_cross_validation(config),
        "sensitivity": run_sensitivity(config),
        "runtime": benchmark_runtime(config),
        "report": build_report(config),
    }
    return results


if __name__ == "__main__":
    raise SystemExit(main())
