from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from slowdos_rbf.config import Config
from slowdos_rbf.data import load_arrays, load_preprocess
from slowdos_rbf.io import ensure_dir, write_json
from slowdos_rbf.metrics import evaluate_predictions, report_to_frame
from slowdos_rbf.plots import plot_confusion_matrix, plot_per_class_accuracy
from slowdos_rbf.rbfnn import RBFNNClassifier


MODEL_ORDER = ["RBFNN", "RandomForest", "LightGBM"]


def train_classifiers(config: Config) -> dict[str, Any]:
    ensure_dir(config.paths.models_dir)
    ensure_dir(config.paths.tables_dir)
    ensure_dir(config.paths.figures_dir)
    arrays = load_arrays(config)
    preprocess = load_preprocess(config)
    class_names = list(preprocess["class_names"])
    latent = load_main_latents(config)
    x_train = latent["train"]
    x_test = latent["test"]
    y_train = arrays["y_train"]
    y_test = arrays["y_test"]
    results: dict[str, Any] = {}

    rbfnn = RBFNNClassifier(
        n_centers=config.rbfnn.centers,
        sigma=config.rbfnn.sigma,
        regularization=config.rbfnn.regularization,
        random_state=config.seed,
        kmeans_batch_size=config.rbfnn.kmeans_batch_size,
        rbf_batch_size=config.rbfnn.rbf_batch_size,
    )
    results["RBFNN"] = _fit_eval_save("RBFNN", rbfnn, x_train, y_train, x_test, y_test, class_names, config)

    rf = GridSearchCV(
        RandomForestClassifier(random_state=config.seed, n_jobs=1),
        param_grid={
            "n_estimators": config.random_forest.n_estimators,
            "max_depth": config.random_forest.max_depth,
            "min_samples_split": config.random_forest.min_samples_split,
        },
        cv=config.random_forest.cv_folds,
        scoring="accuracy",
        n_jobs=config.random_forest.n_jobs,
    )
    results["RandomForest"] = _fit_eval_save("RandomForest", rf, x_train, y_train, x_test, y_test, class_names, config)

    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise ImportError("LightGBM is required. Activate the slowdos-rbf-py311 environment.") from exc

    lgbm = GridSearchCV(
        LGBMClassifier(
            objective="multiclass",
            random_state=config.seed,
            n_jobs=1,
            verbosity=-1,
        ),
        param_grid={
            "num_leaves": config.lightgbm.num_leaves,
            "learning_rate": config.lightgbm.learning_rate,
            "reg_alpha": config.lightgbm.reg_alpha,
            "reg_lambda": config.lightgbm.reg_lambda,
        },
        cv=config.lightgbm.cv_folds,
        scoring="accuracy",
        n_jobs=config.lightgbm.n_jobs,
    )
    results["LightGBM"] = _fit_eval_save("LightGBM", lgbm, x_train, y_train, x_test, y_test, class_names, config)

    combined_rows = []
    for model_name, payload in results.items():
        frame = report_to_frame(payload["metrics"], class_names)
        frame.insert(0, "model", model_name)
        combined_rows.append(frame)
    combined = pd.concat(combined_rows, ignore_index=True)
    combined.to_csv(config.paths.tables_dir / "classification_report_table.csv", index=False)
    plot_per_class_accuracy(
        {name: payload["metrics"] for name, payload in results.items()},
        class_names,
        config.paths.figures_dir / "per_class_accuracy.svg",
    )
    write_json(config.paths.data_dir / "classifier_metrics.json", results)
    return results


def load_main_latents(config: Config) -> dict[str, np.ndarray]:
    latent_dir = config.paths.models_dir / "autoencoder"
    paths = {
        "full": latent_dir / "latent_full.npy",
        "train": latent_dir / "latent_train.npy",
        "test": latent_dir / "latent_test.npy",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Latent feature files missing: {missing}")
    return {name: np.load(path) for name, path in paths.items()}


def train_fixed_classifier(
    model_name: str,
    config: Config,
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> Any:
    if model_name == "RBFNN":
        return RBFNNClassifier(
            n_centers=config.rbfnn.centers,
            sigma=config.rbfnn.sigma,
            regularization=config.rbfnn.regularization,
            random_state=config.seed,
            kmeans_batch_size=config.rbfnn.kmeans_batch_size,
            rbf_batch_size=config.rbfnn.rbf_batch_size,
        ).fit(x_train, y_train)
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=2,
            random_state=config.seed,
            n_jobs=config.random_forest.n_jobs,
        ).fit(x_train, y_train)
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            num_leaves=63,
            learning_rate=0.05,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=config.seed,
            n_jobs=config.lightgbm.n_jobs,
            verbosity=-1,
        ).fit(x_train, y_train)
    raise ValueError(f"Unknown model name: {model_name}")


def _fit_eval_save(
    name: str,
    estimator: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    config: Config,
) -> dict[str, Any]:
    started = time.perf_counter()
    estimator.fit(x_train, y_train)
    train_seconds = time.perf_counter() - started
    fitted = estimator.best_estimator_ if hasattr(estimator, "best_estimator_") else estimator
    if hasattr(fitted, "n_jobs"):
        try:
            if name == "RandomForest":
                fitted.set_params(n_jobs=config.random_forest.n_jobs)
            elif name == "LightGBM":
                fitted.set_params(n_jobs=config.lightgbm.n_jobs)
        except ValueError:
            pass
    y_pred = fitted.predict(x_test)
    metrics = evaluate_predictions(y_test, y_pred, class_names)
    output_dir = ensure_dir(config.paths.models_dir / name)
    joblib.dump(fitted, output_dir / "model.joblib")
    best_params = getattr(estimator, "best_params_", None)
    payload = {
        "model": name,
        "train_seconds": train_seconds,
        "best_params": best_params,
        "metrics": metrics,
        "model_path": str(output_dir / "model.joblib"),
    }
    write_json(output_dir / "metrics.json", payload)
    report_to_frame(metrics, class_names).to_csv(config.paths.tables_dir / f"{name}_classification_report.csv", index=False)
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        f"{name} Confusion Matrix",
        config.paths.figures_dir / f"{name}_confusion_matrix.svg",
    )
    return payload
