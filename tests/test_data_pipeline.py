from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from slowdos_rbf.config import (
    AutoencoderConfig,
    Config,
    DataConfig,
    ExperimentConfig,
    LightGBMConfig,
    PathConfig,
    RandomForestConfig,
    RbfnnConfig,
)
from slowdos_rbf.data import prepare_data


TARGET_LABELS = ["BENIGN", "DoS slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye"]


def test_prepare_data_filters_balances_and_keeps_77_features(tmp_path: Path) -> None:
    csv_path = tmp_path / "wednesday.csv"
    feature_columns = [f"feature_{idx}" for idx in range(77)] + ["Fwd Header Length.1"]
    rows = []
    for label in [*TARGET_LABELS, "Heartbleed"]:
        for idx in range(10):
            row = {column: float(idx + 1) for column in feature_columns}
            row["Label"] = label
            rows.append(row)
    rows[0]["feature_0"] = np.inf
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    config = _config(tmp_path, csv_path)
    summary = prepare_data(config)

    assert summary["feature_count"] == 77
    assert "Heartbleed" not in summary["balanced_counts"]
    assert set(summary["balanced_counts"]) == set(TARGET_LABELS)
    assert set(summary["balanced_counts"].values()) == {9}
    assert config.paths.arrays_npz.exists()
    arrays = np.load(config.paths.arrays_npz)
    assert arrays["x"].shape[1] == 77


def _config(tmp_path: Path, csv_path: Path) -> Config:
    return Config(
        project_root=tmp_path,
        seed=42,
        paths=PathConfig(source_csv=csv_path, run_dir=tmp_path / "run"),
        data=DataConfig(target_labels=TARGET_LABELS, test_size=0.2),
        autoencoder=AutoencoderConfig(epochs=1),
        rbfnn=RbfnnConfig(centers=5),
        random_forest=RandomForestConfig(n_estimators=[5], max_depth=[5], min_samples_split=[2]),
        lightgbm=LightGBMConfig(num_leaves=[7], learning_rate=[0.1], reg_alpha=[0.0], reg_lambda=[0.0]),
        experiments=ExperimentConfig(cv_folds=2, latent_dims=[2]),
        paper_reference={},
    )
