"""Edge-layer slow-DoS detection: a tiered edge->cloud cascade.

Deployment model (see ``docs/REPORT.md`` §7):

    clients -> edge gateway / reverse proxy -> cloud / central IDS
                  |                               |
                  binary detector                 full 5-class classifier
                  (benign vs any slow-DoS)        (slowloris / slowhttptest / hulk /
                  high attack-recall               goldeneye / benign)

The edge runs a tiny binary detector on the autoencoder latent. Only flows it flags as
attack are escalated to the heavy multiclass cloud stage; unflagged flows are answered as
benign at the edge. This trades a small accuracy cost for a large reduction in flows hitting
the expensive stage (``compute saved``).
"""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.linear_model import LogisticRegression

from slowdos_rbf.autoencoder import load_autoencoder, resolve_device
from slowdos_rbf.classifiers import load_main_latents
from slowdos_rbf.config import Config
from slowdos_rbf.data import load_arrays, load_preprocess
from slowdos_rbf.io import ensure_dir, file_size_mb, write_json
from slowdos_rbf.metrics import evaluate_predictions
from slowdos_rbf.plots import plot_edge_cascade


THRESHOLDS = [round(t, 2) for t in np.linspace(0.05, 0.95, 19)]
DEFAULT_TARGET_RECALL = 0.99


def _benign_index(class_names: list[str]) -> int:
    for token in ("BENIGN", "Benign", "benign"):
        if token in class_names:
            return class_names.index(token)
    raise ValueError(f"No benign class found in {class_names}.")


def _load_cloud(config: Config, cloud_model: str):
    path = config.paths.models_dir / cloud_model / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Cloud model {cloud_model} not found at {path}. Run train-classifiers first."
        )
    return joblib.load(path), path


def train_edge_cascade(config: Config, cloud_model: str = "RandomForest") -> dict[str, Any]:
    """Train the binary edge detector and simulate the edge->cloud cascade over thresholds."""
    started = time.perf_counter()
    preprocess = load_preprocess(config)
    class_names = list(preprocess["class_names"])
    benign = _benign_index(class_names)
    arrays = load_arrays(config)
    latent = load_main_latents(config)
    x_train, x_test = latent["train"], latent["test"]
    y_train, y_test = arrays["y_train"], arrays["y_test"]

    y_train_bin = (y_train != benign).astype(int)
    y_test_bin = (y_test != benign).astype(int)

    edge = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=config.seed)
    edge.fit(x_train, y_train_bin)
    attack_col = list(edge.classes_).index(1)
    proba_attack = edge.predict_proba(x_test)[:, attack_col]

    cloud, cloud_path = _load_cloud(config, cloud_model)
    cloud_pred_all = cloud.predict(x_test)  # multiclass prediction for every test flow

    edge_dir = ensure_dir(config.paths.models_dir / "edge")
    joblib.dump(edge, edge_dir / "binary_model.joblib")

    n_attacks = int(y_test_bin.sum())
    n_benign = int((y_test_bin == 0).sum())

    rows = []
    for threshold in THRESHOLDS:
        flagged = proba_attack >= threshold
        # Cascade decision: escalate flagged -> cloud multiclass; else answer benign at edge.
        final_pred = np.where(flagged, cloud_pred_all, benign)
        metrics = evaluate_predictions(y_test, final_pred, class_names)
        tp = int(np.sum(flagged & (y_test_bin == 1)))
        fp = int(np.sum(flagged & (y_test_bin == 0)))
        rows.append(
            {
                "threshold": threshold,
                "cascade_accuracy": metrics["accuracy"],
                "cascade_macro_f1": metrics["macro_f1"],
                "escalation_rate": float(np.mean(flagged)),
                "compute_saved_fraction": float(1.0 - np.mean(flagged)),
                "edge_attack_recall": float(tp / n_attacks) if n_attacks else 0.0,
                "edge_false_positive_rate": float(fp / n_benign) if n_benign else 0.0,
            }
        )
    frame = pd.DataFrame(rows)
    ensure_dir(config.paths.tables_dir)
    frame.to_csv(config.paths.tables_dir / "edge_cascade_metrics.csv", index=False)
    plot_edge_cascade(frame, config.paths.figures_dir / "edge_cascade_threshold.svg")

    # Single-stage baseline = every flow goes to the cloud multiclass model (escalation 100%).
    baseline_metrics = evaluate_predictions(y_test, cloud_pred_all, class_names)

    # Operating point: largest threshold (most compute saved) that still keeps attack recall high.
    eligible = frame[frame["edge_attack_recall"] >= DEFAULT_TARGET_RECALL]
    chosen = eligible.iloc[eligible["threshold"].argmax()] if not eligible.empty else frame.iloc[0]

    summary = {
        "domain": config.dataset.name,
        "cloud_model": cloud_model,
        "edge_model": "LogisticRegression(balanced)",
        "n_test": int(len(y_test)),
        "n_test_attacks": n_attacks,
        "n_test_benign": n_benign,
        "target_attack_recall": DEFAULT_TARGET_RECALL,
        "operating_point": {
            "threshold": float(chosen["threshold"]),
            "cascade_accuracy": float(chosen["cascade_accuracy"]),
            "cascade_macro_f1": float(chosen["cascade_macro_f1"]),
            "escalation_rate": float(chosen["escalation_rate"]),
            "compute_saved_fraction": float(chosen["compute_saved_fraction"]),
            "edge_attack_recall": float(chosen["edge_attack_recall"]),
            "edge_false_positive_rate": float(chosen["edge_false_positive_rate"]),
        },
        "single_stage_baseline": {
            "accuracy": baseline_metrics["accuracy"],
            "macro_f1": baseline_metrics["macro_f1"],
            "escalation_rate": 1.0,
            "compute_saved_fraction": 0.0,
        },
        "edge_model_size_mb": file_size_mb(edge_dir / "binary_model.joblib"),
        "cloud_model_size_mb": file_size_mb(cloud_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(config.paths.data_dir / "edge_escalation_summary.json", summary)
    return summary


def benchmark_edge(
    config: Config,
    cloud_model: str = "RandomForest",
    devices: list[str] | None = None,
) -> dict[str, Any]:
    """Profile edge stage (encoder + binary detector) vs cloud stage (encoder + multiclass)
    across a device sweep. CPU is the edge/gateway proxy."""
    devices = devices or ["cpu"]
    if config.experiments.benchmark_n_jobs < 1:
        raise ValueError("experiments.benchmark_n_jobs must be at least 1.")
    preprocess = load_preprocess(config)
    class_names = list(preprocess["class_names"])
    benign = _benign_index(class_names)
    arrays = load_arrays(config)
    latent = load_main_latents(config)
    x_test = arrays["x_test"].astype("float32")
    latent_test = latent["test"].astype("float32")

    batch_size = min(config.experiments.benchmark_batch_size, len(x_test))
    x_batch = x_test[:batch_size]
    latent_batch = latent_test[:batch_size]

    edge_path = config.paths.models_dir / "edge" / "binary_model.joblib"
    if not edge_path.exists():
        # Train a binary edge model on the fly so benchmarking is self-contained.
        y_train_bin = (arrays["y_train"] != benign).astype(int)
        edge = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=config.seed)
        edge.fit(latent["train"], y_train_bin)
        ensure_dir(edge_path.parent)
        joblib.dump(edge, edge_path)
    else:
        edge = joblib.load(edge_path)
    cloud, cloud_path = _load_cloud(config, cloud_model)

    # Rapid creation/destruction of prediction pools can race in Windows named
    # pipes. A fixed thread budget also makes edge/cloud cost comparisons explicit.
    if hasattr(cloud, "get_params") and "n_jobs" in cloud.get_params():
        cloud.set_params(n_jobs=config.experiments.benchmark_n_jobs)

    repeats = config.experiments.benchmark_repeats
    rows = []
    available = {d for d in devices if d != "cuda" or torch.cuda.is_available()}
    skipped = [d for d in devices if d not in available]
    for device_name in sorted(available):
        device = resolve_device(device_name)
        encoder = load_autoencoder(config.paths.models_dir / "autoencoder" / "model.pt").to(device)
        encoder.eval()
        for stage, model, size_path in (
            ("edge", edge, edge_path),
            ("cloud", cloud, cloud_path),
        ):
            end_to_end = []
            classifier_only = []
            process = psutil.Process()
            before = process.memory_info().rss
            for _ in range(repeats):
                start = time.perf_counter()
                with torch.no_grad():
                    _, encoded = encoder(torch.from_numpy(x_batch).to(device))
                model.predict(encoded.detach().cpu().numpy())
                end_to_end.append(time.perf_counter() - start)
                start = time.perf_counter()
                model.predict(latent_batch)
                classifier_only.append(time.perf_counter() - start)
            after = process.memory_info().rss
            rows.append(
                {
                    "device": device_name,
                    "stage": stage,
                    "model": "LogisticRegression" if stage == "edge" else cloud_model,
                    "batch_size": batch_size,
                    "classifier_n_jobs": config.experiments.benchmark_n_jobs,
                    "end_to_end_ms_per_1000": float(np.mean(end_to_end) / batch_size * 1000 * 1000),
                    "classifier_ms_per_1000": float(np.mean(classifier_only) / batch_size * 1000 * 1000),
                    "rss_delta_mb": float((after - before) / (1024 * 1024)),
                    "model_size_mb": file_size_mb(size_path),
                }
            )
    frame = pd.DataFrame(rows)
    ensure_dir(config.paths.tables_dir)
    frame.to_csv(config.paths.tables_dir / "edge_vs_cloud_costs.csv", index=False)
    payload = {"rows": rows, "devices_requested": devices, "devices_skipped": skipped}
    write_json(config.paths.data_dir / "edge_vs_cloud_costs.json", payload)
    return payload
