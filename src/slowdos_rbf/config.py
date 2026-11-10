from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathConfig:
    source_csv: Path
    run_dir: Path

    @property
    def data_dir(self) -> Path:
        return self.run_dir / "data"

    @property
    def figures_dir(self) -> Path:
        return self.run_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.run_dir / "tables"

    @property
    def models_dir(self) -> Path:
        return self.run_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.run_dir / "reports"

    @property
    def prepared_parquet(self) -> Path:
        return self.data_dir / "balanced_dataset.parquet"

    @property
    def balanced_raw_parquet(self) -> Path:
        """Unscaled balanced features + string labels, in canonical feature order.

        Dataset-neutral artifact consumed by the cross-dataset evaluator so it can
        re-scale a target domain with the *training* domain's frozen scaler.
        """
        return self.data_dir / "balanced_raw.parquet"

    @property
    def arrays_npz(self) -> Path:
        return self.data_dir / "prepared_arrays.npz"

    @property
    def preprocess_joblib(self) -> Path:
        return self.models_dir / "preprocess.joblib"


@dataclass
class DataConfig:
    target_labels: list[str]
    excluded_labels: list[str] = field(default_factory=lambda: ["Heartbleed"])
    duplicate_feature_columns: list[str] = field(default_factory=lambda: ["Fwd Header Length.1"])
    expected_feature_count: int = 77
    test_size: float = 0.20
    smoke_samples_per_class: int = 120
    # Scaler-fit policy. "full_cleaned" reproduces the paper exactly (MinMaxScaler fit on every
    # cleaned row before balancing/splitting). "train_only" is the leakage-free extension variant
    # (fit on the balanced TRAIN split only, then transform the test split) — use it for defensible
    # extension claims. See docs/REPORT.md §4 and docs/RUNBOOK.md §4.
    scaler_fit: str = "full_cleaned"
    # Combined-domain balancing: "per_class" balances to the global per-class minimum; "per_domain"
    # balances to the per-(domain, class) minimum so each domain contributes equally. Only used by
    # the combined_domains dataset kind.
    balance_mode: str = "per_class"


@dataclass
class DatasetConfig:
    """Identifies the raw source and how to read it.

    ``kind == "single_csv"`` is the frozen CICIDS2017 reproduction path. ``kind ==
    "multi_csv_days"`` is the CSE-CIC-IDS2018 cross-dataset path (glob + concat day files).
    """

    name: str = "cicids2017"
    kind: str = "single_csv"
    source_glob: str | None = None
    label_column: str = "Label"
    drop_columns: list[str] = field(default_factory=list)
    # For kind == "combined_domains": paths to the per-domain member configs (e.g. the 2017 and
    # 2018 configs). Each member is loaded with its own loader + harmonization, tagged with its
    # dataset.name as the domain, then concatenated onto the shared canonical feature space.
    member_configs: list[str] = field(default_factory=list)


@dataclass
class HarmonizeConfig:
    """Maps a non-canonical source onto the canonical 2017 feature/label space."""

    drop_label_rows: list[str] = field(default_factory=list)
    label_map: dict[str, str] = field(default_factory=dict)
    feature_renames: dict[str, str] = field(default_factory=dict)
    canonical_feature_order_from: str | None = None


@dataclass
class AutoencoderConfig:
    latent_dim: int = 10
    hidden_dims: list[int] = field(default_factory=lambda: [64, 32])
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 0.001
    early_stopping_patience: int = 10
    validation_size: float = 0.10
    device: str = "auto"
    num_workers: int = 2
    pin_memory: bool = True
    encode_batch_size: int = 8192


@dataclass
class RbfnnConfig:
    centers: int = 2000
    sigma: float = 1.5
    regularization: float = 1e-8
    kmeans_batch_size: int = 2048
    rbf_batch_size: int = 4096
    sensitivity_configs: list[tuple[int, int, float]] = field(
        default_factory=lambda: [(300, 10, 1e-4), (400, 100, 1e-4), (2000, 2000, 1e-8)]
    )


@dataclass
class RandomForestConfig:
    n_estimators: list[int] = field(default_factory=lambda: [100, 200, 300])
    max_depth: list[int] = field(default_factory=lambda: [10, 20, 30])
    min_samples_split: list[int] = field(default_factory=lambda: [2, 4, 6])
    cv_folds: int = 5
    n_jobs: int = -1


@dataclass
class LightGBMConfig:
    num_leaves: list[int] = field(default_factory=lambda: [31, 63, 127])
    learning_rate: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.1])
    reg_alpha: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.5])
    reg_lambda: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.5])
    cv_folds: int = 5
    n_jobs: int = -1


@dataclass
class ExperimentConfig:
    cv_folds: int = 5
    latent_dims: list[int] = field(default_factory=lambda: [5, 10, 15, 20])
    tsne_sample_size: int = 5000
    benchmark_repeats: int = 5
    benchmark_batch_size: int = 1000
    # Fix the classifier thread budget for repeatable gateway/runtime measurements.
    benchmark_n_jobs: int = 1


@dataclass
class Config:
    project_root: Path
    seed: int
    paths: PathConfig
    data: DataConfig
    autoencoder: AutoencoderConfig
    rbfnn: RbfnnConfig
    random_forest: RandomForestConfig
    lightgbm: LightGBMConfig
    experiments: ExperimentConfig
    paper_reference: dict[str, Any]
    make_figures: bool = True
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    harmonize: HarmonizeConfig = field(default_factory=HarmonizeConfig)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["project_root"] = str(self.project_root)
        payload["paths"]["source_csv"] = str(self.paths.source_csv)
        payload["paths"]["run_dir"] = str(self.paths.run_dir)
        return payload


def load_config(path: str | Path) -> Config:
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    # Repository configs live under configs/. Resolve their root independently of
    # the caller's working directory; absolute roots also support generated runs.
    base = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    project_root = _resolve(base, raw.get("project_root", ".")).resolve()
    paths_raw = raw.get("paths", {})
    paths = PathConfig(
        source_csv=_resolve(project_root, paths_raw["source_csv"]),
        run_dir=_resolve(project_root, paths_raw.get("run_dir", "artifacts/runs/jcp-rbf-main")),
    )
    rbfnn_raw = raw.get("rbfnn", {})
    sensitivity = [
        (int(item[0]), int(item[1]), float(item[2]))
        for item in rbfnn_raw.get("sensitivity_configs", [(300, 10, 1e-4)])
    ]
    return Config(
        project_root=project_root,
        seed=int(raw.get("seed", 42)),
        paths=paths,
        dataset=DatasetConfig(**raw.get("dataset", {})),
        harmonize=HarmonizeConfig(**raw.get("harmonize", {})),
        data=DataConfig(**raw.get("data", {})),
        autoencoder=AutoencoderConfig(**raw.get("autoencoder", {})),
        rbfnn=RbfnnConfig(
            centers=int(rbfnn_raw.get("centers", 2000)),
            sigma=float(rbfnn_raw.get("sigma", 1.5)),
            regularization=float(rbfnn_raw.get("regularization", 1e-8)),
            kmeans_batch_size=int(rbfnn_raw.get("kmeans_batch_size", 2048)),
            rbf_batch_size=int(rbfnn_raw.get("rbf_batch_size", 4096)),
            sensitivity_configs=sensitivity,
        ),
        random_forest=RandomForestConfig(**raw.get("random_forest", {})),
        lightgbm=LightGBMConfig(**raw.get("lightgbm", {})),
        experiments=ExperimentConfig(**raw.get("experiments", {})),
        paper_reference=raw.get("paper_reference", {}),
        make_figures=bool(raw.get("make_figures", True)),
    )


def apply_smoke_overrides(config: Config) -> None:
    config.paths.run_dir = config.paths.run_dir.parent / f"{config.paths.run_dir.name}-smoke"
    config.data.smoke_samples_per_class = min(config.data.smoke_samples_per_class, 120)
    config.autoencoder.epochs = min(config.autoencoder.epochs, 3)
    config.autoencoder.early_stopping_patience = min(config.autoencoder.early_stopping_patience, 2)
    config.autoencoder.num_workers = 0
    config.autoencoder.encode_batch_size = min(config.autoencoder.encode_batch_size, 512)
    config.rbfnn.centers = min(config.rbfnn.centers, 40)
    config.rbfnn.kmeans_batch_size = min(config.rbfnn.kmeans_batch_size, 256)
    config.rbfnn.rbf_batch_size = min(config.rbfnn.rbf_batch_size, 512)
    config.rbfnn.sensitivity_configs = [(20, 10, 1e-4), (40, 20, 1e-8)]
    config.random_forest.n_estimators = [20]
    config.random_forest.max_depth = [10]
    config.random_forest.min_samples_split = [2]
    config.random_forest.cv_folds = 3
    config.random_forest.n_jobs = 2
    config.lightgbm.num_leaves = [31]
    config.lightgbm.learning_rate = [0.05]
    config.lightgbm.reg_alpha = [0.1]
    config.lightgbm.reg_lambda = [0.1]
    config.lightgbm.cv_folds = 3
    config.lightgbm.n_jobs = 2
    config.experiments.cv_folds = 3
    config.experiments.latent_dims = [5, 10]
    config.experiments.tsne_sample_size = 400
    config.experiments.benchmark_repeats = 2
    config.experiments.benchmark_batch_size = 200


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path
