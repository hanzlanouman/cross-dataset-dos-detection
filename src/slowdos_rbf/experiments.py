from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from slowdos_rbf.autoencoder import train_autoencoder
from slowdos_rbf.classifiers import MODEL_ORDER, load_main_latents, train_fixed_classifier
from slowdos_rbf.config import Config
from slowdos_rbf.data import load_arrays, load_preprocess
from slowdos_rbf.io import ensure_dir, write_json
from slowdos_rbf.metrics import evaluate_predictions
from slowdos_rbf.plots import plot_cv, plot_sensitivity, plot_tsne
from slowdos_rbf.rbfnn import RBFNNClassifier


def run_cross_validation(config: Config) -> dict[str, Any]:
    arrays = load_arrays(config)
    preprocess = load_preprocess(config)
    class_names = list(preprocess["class_names"])
    latent = load_main_latents(config)["full"]
    y = arrays["y"]
    folds = StratifiedKFold(n_splits=config.experiments.cv_folds, shuffle=True, random_state=config.seed)
    rows = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds.split(latent, y), start=1):
        for model_name in MODEL_ORDER:
            started = time.perf_counter()
            model = train_fixed_classifier(model_name, config, latent[train_idx], y[train_idx])
            y_pred = model.predict(latent[test_idx])
            metrics = evaluate_predictions(y[test_idx], y_pred, class_names)
            rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
    frame = pd.DataFrame(rows)
    ensure_dir(config.paths.tables_dir)
    frame.to_csv(config.paths.tables_dir / "cross_validation_results.csv", index=False)
    summary = (
        frame.groupby("model", as_index=False)
        .agg(mean_accuracy=("accuracy", "mean"), std_accuracy=("accuracy", "std"), mean_macro_f1=("macro_f1", "mean"))
        .to_dict(orient="records")
    )
    payload = {"folds": rows, "summary": summary}
    write_json(config.paths.data_dir / "cross_validation_results.json", payload)
    plot_cv(frame, config.paths.figures_dir / "cross_validation_accuracy.svg")
    return payload


def run_sensitivity(config: Config) -> dict[str, Any]:
    arrays = load_arrays(config)
    preprocess = load_preprocess(config)
    class_names = list(preprocess["class_names"])
    y_train = arrays["y_train"]
    y_test = arrays["y_test"]
    latent = load_main_latents(config)

    rbf_rows = []
    for centers_layer1, centers_layer2, regularization in config.rbfnn.sensitivity_configs:
        started = time.perf_counter()
        model = RBFNNClassifier(
            n_centers=centers_layer1,
            sigma=config.rbfnn.sigma,
            regularization=regularization,
            random_state=config.seed,
            kmeans_batch_size=config.rbfnn.kmeans_batch_size,
            rbf_batch_size=config.rbfnn.rbf_batch_size,
        ).fit(latent["train"], y_train)
        y_pred = model.predict(latent["test"])
        metrics = evaluate_predictions(y_test, y_pred, class_names)
        rbf_rows.append(
            {
                "centers_layer1": centers_layer1,
                "centers_layer2_reported": centers_layer2,
                "regularization": regularization,
                "training_time_seconds": time.perf_counter() - started,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    rbf_frame = pd.DataFrame(rbf_rows)
    rbf_frame.to_csv(config.paths.tables_dir / "rbfnn_sensitivity.csv", index=False)
    plot_sensitivity(
        rbf_frame,
        "centers_layer1",
        "accuracy",
        "RBFNN Sensitivity to Number of Centers",
        config.paths.figures_dir / "rbfnn_sensitivity.svg",
    )

    latent_rows = []
    for latent_dim in config.experiments.latent_dims:
        summary = train_autoencoder(config, latent_dim=latent_dim, output_name=f"autoencoder_latent_{latent_dim}")
        latent_dir = config.paths.models_dir / f"autoencoder_latent_{latent_dim}"
        x_train = np.load(latent_dir / "latent_train.npy")
        x_test = np.load(latent_dir / "latent_test.npy")
        started = time.perf_counter()
        model = RBFNNClassifier(
            n_centers=config.rbfnn.centers,
            sigma=config.rbfnn.sigma,
            regularization=config.rbfnn.regularization,
            random_state=config.seed,
            kmeans_batch_size=config.rbfnn.kmeans_batch_size,
            rbf_batch_size=config.rbfnn.rbf_batch_size,
        ).fit(x_train, y_train)
        y_pred = model.predict(x_test)
        metrics = evaluate_predictions(y_test, y_pred, class_names)
        latent_rows.append(
            {
                "latent_dim": latent_dim,
                "best_val_mse": summary["best_val_loss"],
                "rbfnn_accuracy": metrics["accuracy"],
                "rbfnn_macro_f1": metrics["macro_f1"],
                "rbfnn_training_time_seconds": time.perf_counter() - started,
            }
        )
    latent_frame = pd.DataFrame(latent_rows)
    latent_frame.to_csv(config.paths.tables_dir / "latent_dimension_sensitivity.csv", index=False)
    plot_sensitivity(
        latent_frame,
        "latent_dim",
        "rbfnn_accuracy",
        "RBFNN Accuracy by Autoencoder Latent Dimension",
        config.paths.figures_dir / "latent_dimension_accuracy.svg",
    )
    plot_sensitivity(
        latent_frame,
        "latent_dim",
        "best_val_mse",
        "Autoencoder Reconstruction MSE by Latent Dimension",
        config.paths.figures_dir / "latent_dimension_reconstruction.svg",
    )

    payload = {"rbfnn_sensitivity": rbf_rows, "latent_dimension_sensitivity": latent_rows}
    write_json(config.paths.data_dir / "sensitivity_results.json", payload)
    return payload


def build_tsne(config: Config) -> dict[str, Any]:
    arrays = load_arrays(config)
    preprocess = load_preprocess(config)
    latent = load_main_latents(config)["full"]
    y = arrays["y"]
    class_names = list(preprocess["class_names"])
    out = config.paths.figures_dir / "latent_tsne.svg"
    plot_tsne(latent, y, class_names, config.experiments.tsne_sample_size, config.seed, out)
    payload = {"figure": str(out), "sample_size": min(len(y), config.experiments.tsne_sample_size)}
    write_json(config.paths.data_dir / "tsne_summary.json", payload)
    return payload
