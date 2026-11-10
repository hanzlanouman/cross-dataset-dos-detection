from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from slowdos_rbf.config import Config
from slowdos_rbf.io import read_json, write_markdown


def build_report(config: Config) -> dict[str, Any]:
    if (config.paths.models_dir / "autoencoder" / "latent_full.npy").exists():
        from slowdos_rbf.experiments import build_tsne

        build_tsne(config)

    data_summary = _read_optional(config.paths.data_dir / "data_summary.json")
    ae_summary = _read_optional(config.paths.data_dir / "autoencoder_summary.json")
    classifier_metrics = _read_optional(config.paths.data_dir / "classifier_metrics.json")
    cv_results = _read_optional(config.paths.data_dir / "cross_validation_results.json")
    sensitivity = _read_optional(config.paths.data_dir / "sensitivity_results.json")
    runtime = _read_optional(config.paths.data_dir / "runtime_costs.json")

    lines = [
        "# CICIDS2017 Hybrid Autoencoder + RBFNN Reproduction",
        "",
        "## Reproduction Boundary",
        "",
        "This run targets a method-faithful reproduction of the JCP 2026 paper. Exact numeric equality is not expected because the paper does not publish source code, sampled row indices, a random seed, or exact RBFNN implementation details.",
        "",
        "## Dataset",
        "",
    ]
    if data_summary:
        lines.extend(
            [
                f"- Source CSV: `{data_summary.get('source_csv')}`",
                f"- Feature count: `{data_summary.get('feature_count')}`",
                f"- Rows after cleaning: `{data_summary.get('rows_after_cleaning')}`",
                f"- Balanced rows: `{data_summary.get('rows_balanced')}`",
                f"- Class counts after balancing: `{data_summary.get('balanced_counts')}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Autoencoder",
            "",
        ]
    )
    if ae_summary:
        lines.extend(
            [
                f"- Input dimension: `{ae_summary.get('input_dim')}`",
                f"- Hidden dimensions: `{ae_summary.get('hidden_dims')}`",
                f"- Latent dimension: `{ae_summary.get('latent_dim')}`",
                f"- Epochs run: `{ae_summary.get('epochs_ran')}`",
                f"- Best validation MSE: `{ae_summary.get('best_val_loss'):.6f}`",
                "",
            ]
        )
    lines.extend(["## Test Metrics", ""])
    if classifier_metrics:
        rows = []
        for model, payload in classifier_metrics.items():
            metrics = payload["metrics"]
            rows.append(
                {
                    "Model": model,
                    "Accuracy": metrics["accuracy"],
                    "Macro F1": metrics["macro_f1"],
                    "Weighted F1": metrics["weighted_f1"],
                    "Paper Accuracy Target": _paper_target(config, model),
                    "Train Time (s)": payload.get("train_seconds"),
                }
            )
        lines.append(_markdown_table(pd.DataFrame(rows)))
        lines.append("")
    lines.extend(["## Cross-Validation", ""])
    if cv_results:
        lines.append(_markdown_table(pd.DataFrame(cv_results.get("summary", []))))
        lines.append("")
    lines.extend(["## Sensitivity", ""])
    if sensitivity:
        if sensitivity.get("rbfnn_sensitivity"):
            lines.append("RBFNN center/regularization sensitivity:")
            lines.append("")
            lines.append(_markdown_table(pd.DataFrame(sensitivity["rbfnn_sensitivity"])))
            lines.append("")
        if sensitivity.get("latent_dimension_sensitivity"):
            lines.append("Latent-dimension sensitivity:")
            lines.append("")
            lines.append(_markdown_table(pd.DataFrame(sensitivity["latent_dimension_sensitivity"])))
            lines.append("")
    lines.extend(["## Runtime", ""])
    if runtime and runtime.get("rows"):
        lines.append(_markdown_table(pd.DataFrame(runtime["rows"])))
        lines.append("")
    lines.extend(
        [
            "## Generated Figures",
            "",
            "- `dataset_distribution_before_after.svg`",
            "- `autoencoder_architecture.svg`",
            "- `autoencoder_loss.svg`",
            "- `RBFNN_confusion_matrix.svg`",
            "- `RandomForest_confusion_matrix.svg`",
            "- `LightGBM_confusion_matrix.svg`",
            "- `per_class_accuracy.svg`",
            "- `cross_validation_accuracy.svg`",
            "- `rbfnn_sensitivity.svg`",
            "- `latent_dimension_accuracy.svg`",
            "- `latent_dimension_reconstruction.svg`",
            "- `latent_tsne.svg`",
            "",
            "## Known Paper Ambiguities",
            "",
            "- The paper states the primary autoencoder compresses 77 features to 10 latent features, but later discusses a 15-dimensional latent representation. This implementation uses 10 for the main run and reports sensitivity for 5, 10, 15, and 20.",
            "- The exact RBFNN implementation is not published. This implementation uses deterministic MiniBatchKMeans centers, a Gaussian RBF transform, and a one-vs-rest ridge output layer.",
            "- The exact random seed and selected balanced row indices are not published, so small metric differences are expected.",
            "",
        ]
    )
    report_path = config.paths.reports_dir / "reproduction_report.md"
    write_markdown(report_path, "\n".join(lines))
    return {"report": str(report_path)}


def _read_optional(path: Path) -> dict[str, Any]:
    return read_json(path) if path.exists() else {}


def _paper_target(config: Config, model: str) -> float | None:
    key = {
        "RBFNN": "rbfnn_accuracy",
        "RandomForest": "rf_accuracy",
        "LightGBM": "lightgbm_accuracy",
    }.get(model)
    if key is None:
        return None
    return config.paper_reference.get(key)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    headers = [str(column) for column in display.columns]
    rows = [[str(value) for value in row] for row in display.to_numpy()]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)
