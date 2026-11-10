"""Cross-dataset generalization between CICIDS2017 and CSE-CIC-IDS2018.

Headline scientific result of the extension: does a slow-DoS detector trained on one
domain survive a different network/year for the same attack family?

Hard rule (do not violate): the MinMaxScaler and feature order are frozen on the *training*
domain and applied unchanged to the target domain. The scaler is NEVER refit on the target
domain — that would leak target statistics and invalidate the generalization measurement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from slowdos_rbf.autoencoder import load_autoencoder
from slowdos_rbf.classifiers import MODEL_ORDER
from slowdos_rbf.config import Config, load_config
from slowdos_rbf.data import load_arrays
from slowdos_rbf.io import ensure_dir, write_json, write_markdown
from slowdos_rbf.metrics import evaluate_predictions
from slowdos_rbf.plots import plot_confusion_matrix


@dataclass
class Domain:
    """A fully-trained single-domain run: scaler, encoder, classifiers, and held-out test."""

    name: str
    config: Config
    scaler: Any
    label_encoder: Any
    feature_names: list[str]
    class_names: list[str]
    encoder: Any  # TabularAutoencoder
    classifiers: dict[str, Any]
    latent_test: np.ndarray
    y_test: np.ndarray
    balanced_raw: pd.DataFrame


def load_domain(config: Config) -> Domain:
    preprocess_path = config.paths.preprocess_joblib
    if not preprocess_path.exists():
        raise FileNotFoundError(
            f"Preprocess artifact missing for {config.dataset.name}: {preprocess_path}. "
            "Run the full pipeline for this domain first (run-all)."
        )
    preprocess = joblib.load(preprocess_path)
    encoder_path = config.paths.models_dir / "autoencoder" / "model.pt"
    encoder = load_autoencoder(encoder_path)

    classifiers: dict[str, Any] = {}
    for name in MODEL_ORDER:
        model_path = config.paths.models_dir / name / "model.joblib"
        if model_path.exists():
            classifiers[name] = joblib.load(model_path)
    if not classifiers:
        raise FileNotFoundError(
            f"No trained classifiers found under {config.paths.models_dir}. Run train-classifiers first."
        )

    latent_test = np.load(config.paths.models_dir / "autoencoder" / "latent_test.npy")
    arrays = load_arrays(config)
    if not config.paths.balanced_raw_parquet.exists():
        raise FileNotFoundError(
            f"Unscaled balanced artifact missing: {config.paths.balanced_raw_parquet}. "
            "Re-run prepare-data so the cross-dataset raw features are emitted."
        )
    balanced_raw = pd.read_parquet(config.paths.balanced_raw_parquet)
    return Domain(
        name=config.dataset.name,
        config=config,
        scaler=preprocess["scaler"],
        label_encoder=preprocess["label_encoder"],
        feature_names=list(preprocess["feature_names"]),
        class_names=list(preprocess["class_names"]),
        encoder=encoder,
        classifiers=classifiers,
        latent_test=latent_test.astype("float32"),
        y_test=arrays["y_test"],
        balanced_raw=balanced_raw,
    )


def _encode(encoder: Any, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Encode rows to latent features with a fixed encoder on CPU (edge-proxy device)."""
    encoder = encoder.to(torch.device("cpu"))
    encoder.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size].astype("float32"))
            _, latent = encoder(batch)
            chunks.append(latent.numpy().astype("float32"))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype="float32")


def _project_target(train: Domain, target: Domain) -> tuple[np.ndarray, np.ndarray]:
    """Scale + encode the *target* domain's full balanced set with the *train* domain's
    frozen scaler and autoencoder. Returns (latent, y_true_encoded)."""
    raw = target.balanced_raw
    missing = [c for c in train.feature_names if c not in raw.columns]
    if missing:
        raise ValueError(
            f"Target domain {target.name} is missing {len(missing)} of the training feature columns."
        )
    x_raw = raw[train.feature_names].to_numpy(dtype=np.float32)
    x_scaled = train.scaler.transform(x_raw).astype("float32")
    latent = _encode(train.encoder, x_scaled)
    y_true = train.label_encoder.transform(raw["Label"].astype(str).to_numpy())
    return latent, y_true


def _cell(
    train: Domain,
    test: Domain,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Evaluate every classifier from `train` on `test`. Diagonal uses the train domain's
    held-out test split (honest in-domain); off-diagonal uses the target's full balanced set
    (none of which was seen during training, so no leakage)."""
    class_names = train.class_names
    if train.name == test.name:
        latent, y_true = train.latent_test, train.y_test
        split_desc = "held-out test split"
    else:
        latent, y_true = _project_target(train, test)
        split_desc = "full target balanced set (frozen train scaler)"

    rows = []
    figures_dir = ensure_dir(out_dir / "figures")
    for model_name, clf in train.classifiers.items():
        y_pred = clf.predict(latent)
        metrics = evaluate_predictions(y_true, y_pred, class_names)
        row = {
            "train_domain": train.name,
            "test_domain": test.name,
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "n_test": int(len(y_true)),
            "eval_split": split_desc,
        }
        for cls in class_names:
            row[f"recall::{cls}"] = metrics["per_class_accuracy"][cls]
        rows.append({"_metrics": metrics, **row})
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names,
            f"{train.name}->{test.name} | {model_name}",
            figures_dir / f"cm_{train.name}_to_{test.name}_{model_name}.svg",
        )
    return rows


def cross_evaluate(
    config_a: Config,
    config_b: Config,
    out_dir: Path,
) -> dict[str, Any]:
    """Produce the 4-way (A->A, B->B, A->B, B->A) x N-model generalization matrix."""
    started = time.perf_counter()
    ensure_dir(out_dir)
    domain_a = load_domain(config_a)
    domain_b = load_domain(config_b)
    if domain_a.class_names != domain_b.class_names:
        raise ValueError(
            "Class spaces differ between domains; harmonization is required for cross-evaluation.\n"
            f"  {domain_a.name}: {domain_a.class_names}\n  {domain_b.name}: {domain_b.class_names}"
        )

    all_rows: list[dict[str, Any]] = []
    for train, test in ((domain_a, domain_a), (domain_b, domain_b), (domain_a, domain_b), (domain_b, domain_a)):
        all_rows.extend(_cell(train, test, out_dir))

    # Strip the heavy per-cell metrics out of the flat table; keep them in JSON.
    table_rows = [{k: v for k, v in row.items() if k != "_metrics"} for row in all_rows]
    frame = pd.DataFrame(table_rows)
    matrix_path = out_dir / "cross_dataset_matrix.csv"
    frame.to_csv(matrix_path, index=False)

    json_payload = {
        "domains": [domain_a.name, domain_b.name],
        "class_names": domain_a.class_names,
        "cells": [
            {
                **{k: v for k, v in row.items() if k != "_metrics"},
                "confusion_matrix": row["_metrics"]["confusion_matrix"],
                "per_class_recall": row["_metrics"]["per_class_accuracy"],
            }
            for row in all_rows
        ],
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(out_dir / "cross_dataset_results.json", json_payload)
    _write_report(out_dir, domain_a.name, domain_b.name, frame)
    return {
        "matrix_csv": str(matrix_path),
        "results_json": str(out_dir / "cross_dataset_results.json"),
        "report": str(out_dir / "cross_dataset_report.md"),
        "rows": table_rows,
    }


def _write_report(out_dir: Path, name_a: str, name_b: str, frame: pd.DataFrame) -> None:
    lines = [
        "# Cross-Dataset Generalization: CICIDS2017 <-> CSE-CIC-IDS2018",
        "",
        f"Domains: **{name_a}** and **{name_b}**. Harmonized 77-feature space; balanced 5-class "
        "slow-DoS + benign. Diagonal cells are each domain's held-out test split; off-diagonal cells "
        "apply the *training* domain's frozen scaler + autoencoder to the entire target balanced set "
        "(no scaler refit on the target).",
        "",
        "## Headline matrix (accuracy / macro-F1)",
        "",
    ]
    pivot_rows = []
    for (train_d, test_d, model), grp in frame.groupby(["train_domain", "test_domain", "model"], sort=False):
        r = grp.iloc[0]
        pivot_rows.append(
            {
                "Train -> Test": f"{train_d} -> {test_d}",
                "Model": model,
                "Accuracy": f"{r['accuracy']:.4f}",
                "Macro-F1": f"{r['macro_f1']:.4f}",
                "Weighted-F1": f"{r['weighted_f1']:.4f}",
                "N test": int(r["n_test"]),
            }
        )
    lines.append(_md_table(pd.DataFrame(pivot_rows)))
    lines.extend(
        [
            "",
            "## Reading the result",
            "",
            "- Diagonal (in-domain) cells are the reproduced/expected high-accuracy baselines.",
            "- A drop on the off-diagonal (cross-domain) cells is a **legitimate finding** — it",
            "  quantifies distribution shift between the two collection environments and CICFlowMeter",
            "  versions for the same attack family, not a code failure.",
            "- Per-class recall for every cell is in `cross_dataset_results.json`; per-cell confusion",
            "  matrices are under `figures/` (when figure rendering is enabled).",
            "",
        ]
    )
    write_markdown(out_dir / "cross_dataset_report.md", "\n".join(lines))


def _md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    headers = [str(c) for c in frame.columns]
    rows = [[str(v) for v in row] for row in frame.to_numpy()]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def run_cross_evaluation(
    config_a_path: str | Path,
    config_b_path: str | Path,
    out_dir: str | Path,
    make_figures: bool = True,
) -> dict[str, Any]:
    from slowdos_rbf.plots import set_figures_enabled

    set_figures_enabled(make_figures)
    config_a = load_config(Path(config_a_path))
    config_b = load_config(Path(config_b_path))
    return cross_evaluate(config_a, config_b, Path(out_dir))
