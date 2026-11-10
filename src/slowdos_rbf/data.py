from __future__ import annotations

import time
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from slowdos_rbf.config import Config
from slowdos_rbf.io import ensure_dir, write_json
from slowdos_rbf.plots import plot_distributions


@dataclass
class LoadedData:
    """Dataset-neutral payload handed from a source loader to the shared finalizer."""

    source_desc: str
    rows_raw: int
    raw_counts_all: dict[str, int]
    rows_target_before_cleaning: int
    raw_target_counts: dict[str, int]
    feature_columns: list[str]
    cleaned_x: pd.DataFrame
    cleaned_y: pd.Series
    clean_counts: dict[str, int]
    dropped_feature_columns: list[str] = field(default_factory=list)
    # Per-row domain tag, aligned with cleaned_x/cleaned_y. Only set by the combined loader;
    # ``None`` for single-domain datasets (the reproduction path).
    domain: pd.Series | None = None


def prepare_data(config: Config, smoke: bool = False) -> dict[str, Any]:
    """Prepare a balanced, scaled dataset and emit the dataset-neutral artifacts.

    Dispatches on ``config.dataset.kind``:
      * ``single_csv``     — the frozen CICIDS2017 reproduction path (unchanged behavior).
      * ``multi_csv_days`` — the harmonized CSE-CIC-IDS2018 cross-dataset path.

    Both paths converge on :func:`_finalize`, which writes the identical artifact set
    (``prepared_arrays.npz``, ``preprocess.joblib``, parquet files, summary, figures).
    """
    started = time.perf_counter()
    ensure_dir(config.paths.data_dir)
    ensure_dir(config.paths.models_dir)
    ensure_dir(config.paths.figures_dir)
    ensure_dir(config.paths.tables_dir)

    loaded = _load_source(config)
    return _finalize(config, loaded, smoke=smoke, started=started)


def _load_source(config: Config) -> LoadedData:
    """Dispatch to the loader for ``config.dataset.kind`` (no balancing/scaling here)."""
    kind = config.dataset.kind
    if kind == "single_csv":
        return _load_single_csv(config)
    if kind == "multi_csv_days":
        return _load_multi_csv_days(config)
    if kind == "combined_domains":
        return _load_combined_domains(config)
    raise ValueError(
        f"Unknown dataset.kind: {kind!r} "
        "(expected 'single_csv', 'multi_csv_days', or 'combined_domains')."
    )


def _load_single_csv(config: Config) -> LoadedData:
    """CICIDS2017 reproduction loader — behavior preserved exactly."""
    if not config.paths.source_csv.exists():
        raise FileNotFoundError(f"CICIDS2017 source CSV not found: {config.paths.source_csv}")
    df = pd.read_csv(config.paths.source_csv, low_memory=False)
    df.columns = [column.strip() for column in df.columns]
    if "Label" not in df.columns:
        raise ValueError("Expected a Label column after stripping CICIDS2017 column names.")
    df["Label"] = df["Label"].astype(str).str.strip()
    raw_counts_all = _counts(df["Label"])

    kept = df[df["Label"].isin(config.data.target_labels)].copy()
    kept = kept[~kept["Label"].isin(config.data.excluded_labels)].copy()
    raw_target_counts = _counts(kept["Label"])

    feature_columns = [column for column in kept.columns if column != "Label"]
    for column in config.data.duplicate_feature_columns:
        if column in feature_columns:
            feature_columns.remove(column)
    if len(feature_columns) != config.data.expected_feature_count:
        raise ValueError(
            f"Expected {config.data.expected_feature_count} features after duplicate removal, "
            f"got {len(feature_columns)}."
        )

    cleaned_x, cleaned_y = _clean_numeric(kept[feature_columns], kept["Label"])
    return LoadedData(
        source_desc=str(config.paths.source_csv),
        rows_raw=int(len(df)),
        raw_counts_all=raw_counts_all,
        rows_target_before_cleaning=int(len(kept)),
        raw_target_counts=raw_target_counts,
        feature_columns=feature_columns,
        cleaned_x=cleaned_x,
        cleaned_y=cleaned_y,
        clean_counts=_counts(cleaned_y),
        dropped_feature_columns=list(config.data.duplicate_feature_columns),
    )


def _load_multi_csv_days(config: Config) -> LoadedData:
    """CSE-CIC-IDS2018 loader: glob+concat day files, harmonize onto the 2017 space.

    See ``docs/cicids2018_schema.md`` for the verified label map, the 77-feature
    rename map, and the data-quality gotchas handled below.
    """
    source_glob = config.dataset.source_glob
    if not source_glob:
        raise ValueError("dataset.source_glob is required for kind 'multi_csv_days'.")
    pattern = source_glob if Path(source_glob).is_absolute() else str(config.project_root / source_glob)
    files = sorted(glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files matched dataset.source_glob: {pattern}")

    label_column = config.dataset.label_column
    frames = []
    for path in files:
        frame = pd.read_csv(path, low_memory=False)
        frame.columns = [column.strip() for column in frame.columns]
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    if label_column not in df.columns:
        raise ValueError(f"Expected label column {label_column!r} after stripping 2018 column names.")
    df[label_column] = df[label_column].astype(str).str.strip()

    # Gotcha 1: drop stray repeated-header rows (e.g. Label == "Label").
    for sentinel in config.harmonize.drop_label_rows:
        df = df[df[label_column] != sentinel].copy()
    raw_counts_all = _counts(df[label_column])

    # Harmonize labels onto the canonical 2017 strings, then keep the target classes.
    label_map = config.harmonize.label_map
    if label_map:
        df[label_column] = df[label_column].map(lambda value: label_map.get(value, value))
    df = df.rename(columns={label_column: "Label"})
    kept = df[df["Label"].isin(config.data.target_labels)].copy()
    kept = kept[~kept["Label"].isin(config.data.excluded_labels)].copy()
    raw_target_counts = _counts(kept["Label"])

    # Drop non-feature columns (Timestamp, Protocol), rename 2018 -> 2017 feature names.
    kept = kept.drop(columns=[c for c in config.dataset.drop_columns if c in kept.columns])
    if config.harmonize.feature_renames:
        kept = kept.rename(columns=config.harmonize.feature_renames)

    feature_columns = _canonical_feature_order(config)
    missing = [column for column in feature_columns if column not in kept.columns]
    if missing:
        raise ValueError(
            f"2018 harmonization is missing {len(missing)} canonical features after rename: {missing[:5]}..."
        )
    if len(feature_columns) != config.data.expected_feature_count:
        raise ValueError(
            f"Canonical feature order has {len(feature_columns)} columns, "
            f"expected {config.data.expected_feature_count}."
        )

    cleaned_x, cleaned_y = _clean_numeric(kept[feature_columns], kept["Label"])
    return LoadedData(
        source_desc=f"{config.dataset.name}: {', '.join(Path(f).name for f in files)}",
        rows_raw=int(len(df)),
        raw_counts_all=raw_counts_all,
        rows_target_before_cleaning=int(len(kept)),
        raw_target_counts=raw_target_counts,
        feature_columns=feature_columns,
        cleaned_x=cleaned_x,
        cleaned_y=cleaned_y,
        clean_counts=_counts(cleaned_y),
        dropped_feature_columns=list(config.dataset.drop_columns),
    )


def _load_combined_domains(config: Config) -> LoadedData:
    """Load several per-domain member datasets and concatenate onto one canonical space.

    Each member config is loaded with its own loader + harmonization (so the giant 2018 rename
    map is reused, not duplicated), reindexed to a single shared feature order, then stacked.
    A ``domain`` tag (the member's ``dataset.name``) is attached per row so the finalizer can
    balance per-domain and emit domain-stratified train/test splits for robustness evaluation.
    """
    from slowdos_rbf.config import load_config

    members = config.dataset.member_configs
    if not members:
        raise ValueError("dataset.member_configs is required for kind 'combined_domains'.")

    loaded_members: list[LoadedData] = []
    domain_names: list[str] = []
    for member_path in members:
        path = Path(member_path) if Path(member_path).is_absolute() else config.project_root / member_path
        if not path.exists():
            raise FileNotFoundError(f"Combined member config not found: {path}")
        member_config = load_config(path)
        loaded_members.append(_load_source(member_config))
        domain_names.append(member_config.dataset.name)

    # Anchor every member on the first member's feature order so columns align before concat.
    canonical_order = list(loaded_members[0].feature_columns)
    frames_x, parts_y, parts_domain = [], [], []
    raw_counts_all: dict[str, int] = {}
    raw_target_counts: dict[str, int] = {}
    rows_raw = 0
    rows_target_before_cleaning = 0
    dropped: list[str] = []
    for domain_name, member in zip(domain_names, loaded_members):
        missing = [c for c in canonical_order if c not in member.cleaned_x.columns]
        if missing:
            raise ValueError(
                f"Combined member {domain_name!r} is missing {len(missing)} canonical features: {missing[:5]}..."
            )
        member_x = member.cleaned_x[canonical_order].reset_index(drop=True)
        member_y = member.cleaned_y.reset_index(drop=True)
        frames_x.append(member_x)
        parts_y.append(member_y)
        parts_domain.append(pd.Series([domain_name] * len(member_x)))
        rows_raw += member.rows_raw
        rows_target_before_cleaning += member.rows_target_before_cleaning
        for label, count in member.raw_counts_all.items():
            raw_counts_all[f"{domain_name}::{label}"] = count
        for label, count in member.raw_target_counts.items():
            raw_target_counts[f"{domain_name}::{label}"] = count
        for column in member.dropped_feature_columns:
            if column not in dropped:
                dropped.append(column)

    cleaned_x = pd.concat(frames_x, ignore_index=True)
    cleaned_y = pd.concat(parts_y, ignore_index=True)
    domain = pd.concat(parts_domain, ignore_index=True)
    return LoadedData(
        source_desc=f"{config.dataset.name}: " + " + ".join(domain_names),
        rows_raw=int(rows_raw),
        raw_counts_all=raw_counts_all,
        rows_target_before_cleaning=int(rows_target_before_cleaning),
        raw_target_counts=raw_target_counts,
        feature_columns=canonical_order,
        cleaned_x=cleaned_x,
        cleaned_y=cleaned_y,
        clean_counts=_counts(cleaned_y),
        dropped_feature_columns=dropped,
        domain=domain,
    )


def _canonical_feature_order(config: Config) -> list[str]:
    """Read the frozen 2017 feature order so a 2017-trained scaler/model accepts 2018 inputs."""
    source = config.harmonize.canonical_feature_order_from
    if not source:
        raise ValueError("harmonize.canonical_feature_order_from is required for kind 'multi_csv_days'.")
    path = Path(source) if Path(source).is_absolute() else config.project_root / source
    if not path.exists():
        raise FileNotFoundError(
            f"Canonical feature order file not found: {path}. Run the 2017 reproduction first."
        )
    order = pd.read_csv(path)["feature"].astype(str).str.strip().tolist()
    return order


def _clean_numeric(features: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Shared cleaning: coerce numeric, drop +/-inf and NaN rows. Identical for both datasets."""
    x = features.apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan)
    clean_mask = x.notna().all(axis=1)
    cleaned_x = x.loc[clean_mask].astype("float32")
    cleaned_y = labels.loc[clean_mask].copy()
    return cleaned_x, cleaned_y


def _balance(work: pd.DataFrame, config: Config, smoke: bool, has_domain: bool) -> pd.DataFrame:
    """Downsample to a balanced set, then shuffle. Identical to the frozen reproduction for the
    default (single-domain, per_class) path; adds an optional per-(domain, class) mode."""
    seed = config.seed
    cap = config.data.smoke_samples_per_class
    parts = []
    if has_domain and config.data.balance_mode == "per_domain":
        domains = sorted(work["_domain"].unique())
        group_sizes = [
            int(((work["_domain"] == d) & (work["Label"] == label)).sum())
            for d in domains
            for label in config.data.target_labels
        ]
        per = min(group_sizes)
        per = min(per, cap) if smoke else per
        for domain in domains:
            for label in config.data.target_labels:
                rows = work[(work["_domain"] == domain) & (work["Label"] == label)]
                parts.append(rows.sample(n=per, replace=False, random_state=seed))
    else:
        per = min(int((work["Label"] == label).sum()) for label in config.data.target_labels)
        per = min(per, cap) if smoke else per
        for label in config.data.target_labels:
            rows = work[work["Label"] == label]
            parts.append(rows.sample(n=per, replace=False, random_state=seed))
    balanced = pd.concat(parts, ignore_index=True)
    return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _finalize(config: Config, loaded: LoadedData, smoke: bool, started: float) -> dict[str, Any]:
    """Encode labels, balance, split, scale, and write the dataset-neutral artifacts.

    Scaler-fit policy (``config.data.scaler_fit``):
      * ``full_cleaned`` — fit MinMaxScaler on every cleaned row (paper-faithful reproduction).
      * ``train_only``   — fit on the balanced TRAIN split only (leakage-free extension variant).

    For the default single-domain / ``full_cleaned`` / ``per_class`` path the emitted arrays are
    identical to the frozen reproduction (scaling is per-row independent, and balancing/splitting
    use the same RNG-seeded selection regardless of scaling order).
    """
    feature_columns = loaded.feature_columns
    raw_clean = loaded.cleaned_x[feature_columns].reset_index(drop=True)
    cleaned_y = loaded.cleaned_y.reset_index(drop=True)
    domain = loaded.domain.reset_index(drop=True) if loaded.domain is not None else None
    has_domain = domain is not None

    label_encoder = LabelEncoder()
    label_encoder.fit(config.data.target_labels)

    # Working frame in cleaned order: unscaled features + label bookkeeping (+ domain tag).
    work = raw_clean.copy()
    work["Label"] = cleaned_y.to_numpy()
    work["encoded_label"] = label_encoder.transform(cleaned_y.to_numpy())
    # Positional row id to recover unscaled rows for the cross-dataset raw artifact.
    work["_row_id"] = np.arange(len(work), dtype=np.int64)
    if has_domain:
        work["_domain"] = domain.to_numpy()

    balanced = _balance(work, config, smoke, has_domain)
    balanced_counts = _counts(balanced["Label"])

    y = balanced["encoded_label"].to_numpy(dtype=np.int64)
    # Stratify by class alone for single-domain (preserves reproduction split); by (class, domain)
    # for combined so each held-out test split contains both domains for per-domain scoring.
    if has_domain:
        strat = pd.factorize(balanced["encoded_label"].astype(str) + "|" + balanced["_domain"].astype(str))[0]
    else:
        strat = y
    indices = np.arange(len(balanced))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=config.data.test_size,
        stratify=strat,
        random_state=config.seed,
    )

    scaler = MinMaxScaler()
    if config.data.scaler_fit == "train_only":
        scaler.fit(balanced.iloc[train_idx][feature_columns].to_numpy(dtype=np.float32))
    elif config.data.scaler_fit == "full_cleaned":
        scaler.fit(raw_clean.to_numpy(dtype=np.float32))
    else:
        raise ValueError(
            f"Unknown data.scaler_fit: {config.data.scaler_fit!r} (expected 'full_cleaned' or 'train_only')."
        )
    x_scaled = scaler.transform(balanced[feature_columns].to_numpy(dtype=np.float32)).astype("float32")
    x_train, x_test = x_scaled[train_idx], x_scaled[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    balanced_out = pd.DataFrame(x_scaled, columns=feature_columns)
    balanced_out["Label"] = balanced["Label"].to_numpy()
    balanced_out.to_parquet(config.paths.prepared_parquet, index=False)
    # Unscaled balanced rows (same selection) for cross-dataset re-scaling.
    raw_balanced = raw_clean.iloc[balanced["_row_id"].to_numpy()].reset_index(drop=True)
    raw_balanced.insert(len(feature_columns), "Label", balanced["Label"].to_numpy())
    if has_domain:
        raw_balanced["_domain"] = balanced["_domain"].to_numpy()
    raw_balanced.to_parquet(config.paths.balanced_raw_parquet, index=False)
    npz_arrays = {
        "x": x_scaled,
        "y": y,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    if has_domain:
        domain_full = balanced["_domain"].to_numpy().astype(str)
        npz_arrays["domain_full"] = domain_full
        npz_arrays["domain_train"] = domain_full[train_idx]
        npz_arrays["domain_test"] = domain_full[test_idx]
    np.savez_compressed(config.paths.arrays_npz, **npz_arrays)
    joblib.dump(
        {
            "scaler": scaler,
            "label_encoder": label_encoder,
            "feature_names": feature_columns,
            "class_names": list(label_encoder.classes_),
        },
        config.paths.preprocess_joblib,
    )
    pd.DataFrame(
        {
            "encoded_label": list(range(len(label_encoder.classes_))),
            "class_name": list(label_encoder.classes_),
        }
    ).to_csv(config.paths.tables_dir / "label_mapping.csv", index=False)
    summary = {
        "dataset_name": config.dataset.name,
        "dataset_kind": config.dataset.kind,
        "source": loaded.source_desc,
        "source_csv": loaded.source_desc,
        "rows_raw": loaded.rows_raw,
        "rows_target_before_cleaning": loaded.rows_target_before_cleaning,
        "rows_after_cleaning": int(len(raw_clean)),
        "rows_balanced": int(len(balanced)),
        "feature_count": int(len(feature_columns)),
        "raw_counts_all": loaded.raw_counts_all,
        "raw_target_counts": loaded.raw_target_counts,
        "clean_counts": loaded.clean_counts,
        "balanced_counts": balanced_counts,
        "excluded_labels": config.data.excluded_labels,
        "dropped_feature_columns": loaded.dropped_feature_columns,
        "class_names": list(label_encoder.classes_),
        "test_size": config.data.test_size,
        "scaler_fit": config.data.scaler_fit,
        "balance_mode": config.data.balance_mode if has_domain else "per_class",
        "seed": config.seed,
        "smoke": smoke,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if has_domain:
        summary["domain_counts_balanced"] = _counts(balanced["_domain"])
        summary["domain_counts_train"] = _counts(
            pd.Series(balanced["_domain"].to_numpy()[train_idx])
        )
        summary["domain_counts_test"] = _counts(
            pd.Series(balanced["_domain"].to_numpy()[test_idx])
        )
    write_json(config.paths.data_dir / "data_summary.json", summary)
    pd.DataFrame({"feature": feature_columns}).to_csv(config.paths.tables_dir / "feature_list.csv", index=False)
    plot_distributions(
        {label: loaded.raw_target_counts.get(label, 0) for label in config.data.target_labels},
        balanced_counts,
        config.paths.figures_dir / "dataset_distribution_before_after.svg",
    )
    return summary


def load_arrays(config: Config) -> dict[str, np.ndarray]:
    if not config.paths.arrays_npz.exists():
        raise FileNotFoundError(f"Prepared arrays missing: {config.paths.arrays_npz}")
    data = np.load(config.paths.arrays_npz)
    return {key: data[key] for key in data.files}


def load_preprocess(config: Config) -> dict[str, Any]:
    if not config.paths.preprocess_joblib.exists():
        raise FileNotFoundError(f"Preprocess artifact missing: {config.paths.preprocess_joblib}")
    return joblib.load(config.paths.preprocess_joblib)


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in series.value_counts().sort_index().items()}
