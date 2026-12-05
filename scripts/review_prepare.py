"""Build an occurrence-level cohort from original CSVs and assign feature groups globally."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    files = [
        next(Path("data/CICIDS2017/MachineLearningCVE").glob("Wednesday*.csv")),
        *sorted(Path("data/CICIDS2018").glob("*TrafficForML*.csv")),
    ]
    if len(files) != 3:
        raise ValueError("Expected Wednesday 2017 and the two configured 2018 days")
    cfg = yaml.safe_load(Path("configs/cicids2018_rbf.yaml").read_text())
    labels = sorted(cfg["data"]["target_labels"])
    rename = cfg["harmonize"]["feature_renames"]
    names = [c.strip() for c in pd.read_csv(files[0], nrows=0).columns]
    names = [c for c in names if c not in ("Label", "Fwd Header Length.1")]
    assert len(set(names)) == len(names) == 77
    manifest = []
    blocks = []
    files_info = []
    for file_id, path in enumerate(files):
        offset = 0
        for chunk in pd.read_csv(path, chunksize=50000, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            if file_id:
                chunk = chunk.rename(columns=rename)
                chunk["Label"] = chunk.Label.replace(cfg["harmonize"]["label_map"])
            selected = chunk.Label.isin(labels)
            frame = (
                chunk.loc[selected, names].apply(pd.to_numeric, errors="coerce").astype("float32")
            )
            valid = np.isfinite(frame).all(axis=1)
            frame = frame.loc[valid].copy()
            frame[frame == 0] = 0
            key = pd.util.hash_pandas_object(frame, index=False).to_numpy()
            # Avalanche before assigning buckets. Identical vectors across both years share a bucket.
            bits = key.copy()
            bits ^= bits >> np.uint64(30)
            bits *= np.uint64(0xBF58476D1CE4E5B9)
            bits ^= bits >> np.uint64(27)
            bucket = bits % 100
            part = np.where(bucket < 70, 0, np.where(bucket < 85, 1, 2))
            manifest.append(
                pd.DataFrame(
                    dict(
                        file=file_id,
                        row=frame.index,
                        group=key,
                        part=part.astype("uint8"),
                        y=pd.Categorical(chunk.loc[frame.index, "Label"], categories=labels).codes,
                    )
                )
            )
            blocks.append(frame.to_numpy())
            offset += len(chunk)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        files_info.append(dict(path=path.as_posix(), rows=offset, sha256=digest))
    meta = pd.concat(manifest, ignore_index=True)
    assert meta.groupby("group").part.nunique().max() == 1
    assert not meta.duplicated(["file", "row"]).any()
    meta.to_parquet(out / "manifest.parquet", index=False)
    np.save(out / "features.npy", np.concatenate(blocks))
    meta.groupby(["file", "part", "y"]).size().rename("rows").to_csv(out / "counts.csv")
    (out / "data.json").write_text(
        json.dumps(
            dict(
                files=files_info,
                labels=labels,
                features=names,
                partitions=["training", "calibration", "test"],
                rows=len(meta),
            ),
            indent=2,
        )
    )
    print(len(meta), "clean occurrences", meta.group.nunique(), "feature groups")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
