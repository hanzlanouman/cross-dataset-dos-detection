from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from slowdos_rbf.config import (
    AutoencoderConfig,
    Config,
    DataConfig,
    DatasetConfig,
    ExperimentConfig,
    HarmonizeConfig,
    LightGBMConfig,
    PathConfig,
    RandomForestConfig,
    RbfnnConfig,
    load_config,
)
from slowdos_rbf.data import prepare_data


TARGET_LABELS = ["BENIGN", "DoS slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye"]

# Canonical 2017 feature names (synthetic but with the same cardinality, 77).
CANON = [f"feat_{idx}" for idx in range(77)]
# 2018-side abbreviated names that must be renamed onto CANON.
ABBR = [f"f{idx}" for idx in range(77)]
LABEL_MAP_2018 = {
    "Benign": "BENIGN",
    "DoS attacks-Slowloris": "DoS slowloris",
    "DoS attacks-SlowHTTPTest": "DoS Slowhttptest",
    "DoS attacks-Hulk": "DoS Hulk",
    "DoS attacks-GoldenEye": "DoS GoldenEye",
}


def _write_feature_order(tmp_path: Path) -> Path:
    order = tmp_path / "feature_list.csv"
    pd.DataFrame({"feature": CANON}).to_csv(order, index=False)
    return order


def _write_2018_day(path: Path, labels_2018: list[str], rows_per_label: int, stray_header: bool) -> None:
    columns = ["Dst Port", "Protocol", "Timestamp", *ABBR, "Label"]
    records = []
    for label in labels_2018:
        for idx in range(rows_per_label):
            row = {col: float(idx + 1) for col in ABBR}
            row["Dst Port"] = 80.0
            row["Protocol"] = 6.0
            row["Timestamp"] = "01/01/2018 10:00:00"
            row["Label"] = label
            records.append(row)
    frame = pd.DataFrame(records)[columns]
    if stray_header:
        # Reproduce the verified gotcha: a stray repeated-header row (Label == "Label").
        stray = {col: col for col in columns}
        frame = pd.concat([frame, pd.DataFrame([stray])], ignore_index=True)
    frame.to_csv(path, index=False)


def _config(tmp_path: Path, order_path: Path) -> Config:
    renames = {abbr: canon for abbr, canon in zip(ABBR, CANON)}
    return Config(
        project_root=tmp_path,
        seed=42,
        paths=PathConfig(source_csv=tmp_path / "unused.csv", run_dir=tmp_path / "run2018"),
        data=DataConfig(target_labels=TARGET_LABELS, duplicate_feature_columns=[], test_size=0.2),
        autoencoder=AutoencoderConfig(epochs=1),
        rbfnn=RbfnnConfig(centers=5),
        random_forest=RandomForestConfig(n_estimators=[5], max_depth=[5], min_samples_split=[2]),
        lightgbm=LightGBMConfig(num_leaves=[7], learning_rate=[0.1], reg_alpha=[0.0], reg_lambda=[0.0]),
        experiments=ExperimentConfig(cv_folds=2, latent_dims=[2]),
        paper_reference={},
        dataset=DatasetConfig(
            name="cicids2018",
            kind="multi_csv_days",
            source_glob=str(tmp_path / "*.csv"),
            label_column="Label",
            drop_columns=["Timestamp", "Protocol"],
        ),
        harmonize=HarmonizeConfig(
            drop_label_rows=["Label"],
            label_map=LABEL_MAP_2018,
            feature_renames=renames,
            canonical_feature_order_from=str(order_path),
        ),
    )


def test_cicids2018_harmonization_dispatch(tmp_path: Path) -> None:
    order_path = _write_feature_order(tmp_path)
    # Two "day" files, between them covering all five classes + the stray header gotcha.
    _write_2018_day(
        tmp_path / "day_a.csv",
        ["Benign", "DoS attacks-GoldenEye", "DoS attacks-Slowloris"],
        rows_per_label=12,
        stray_header=False,
    )
    _write_2018_day(
        tmp_path / "day_b.csv",
        ["DoS attacks-Hulk", "DoS attacks-SlowHTTPTest"],
        rows_per_label=12,
        stray_header=True,
    )

    config = _config(tmp_path, order_path)
    summary = prepare_data(config)

    # Harmonized onto the canonical 77-feature 2017 space.
    assert summary["feature_count"] == 77
    # 2018 label strings were mapped to canonical 2017 strings.
    assert set(summary["balanced_counts"]) == set(TARGET_LABELS)
    # Balanced to the per-class minimum (12 rows/class here).
    assert set(summary["balanced_counts"].values()) == {12}
    # Stray "Label" header row was dropped, not treated as a class.
    assert "Label" not in summary["balanced_counts"]

    # Standard artifacts plus the new unscaled raw artifact for cross-dataset re-scaling.
    assert config.paths.arrays_npz.exists()
    assert config.paths.balanced_raw_parquet.exists()
    raw = pd.read_parquet(config.paths.balanced_raw_parquet)
    assert list(raw.columns) == [*CANON, "Label"]
    assert set(raw["Label"]) == set(TARGET_LABELS)

    arrays = np.load(config.paths.arrays_npz)
    assert arrays["x"].shape[1] == 77


def test_2018_config_harmonization_is_complete() -> None:
    config = load_config(Path("configs/cicids2018_rbf.yaml"))
    assert config.dataset.kind == "multi_csv_days"
    assert len(config.harmonize.feature_renames) == 77
    assert config.harmonize.label_map["DoS attacks-Slowloris"] == "DoS slowloris"
    # Every renamed target is one of the canonical 2017 names used by the reproduction.
    assert config.harmonize.feature_renames["Dst Port"] == "Destination Port"
