"""Repeat directional RF transfer on the corrected releases for four supported labels."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits
import torch

from review_fit import SEEDS, cohort, encode, fit_rep, scores

LABELS = {"benign": 0, "dos goldeneye": 1, "dos hulk": 2, "dos slowloris": 4}


def sample_files(files):
    """Keep the 8,000 highest random priorities per class and year, across all chunks."""
    fields = list(pd.read_csv(files[0], nrows=0).columns)
    names = ["Dst Port", *fields[fields.index("Flow Duration") : fields.index("ICMP Code")]]
    names = [c for c in names if c not in ("Fwd RST Flags", "Bwd RST Flags")]
    assert len(names) == 77
    pools, counts, hashes = {}, {}, {}
    rng = np.random.default_rng(771)
    for i, file in enumerate(files):
        year = "2017" if i == 0 else "2018"
        counts[file.name] = Counter()
        with file.open("rb") as src:
            hashes[file.name] = hashlib.file_digest(src, "sha256").hexdigest()
        for chunk in pd.read_csv(
            file, usecols=names + ["Label", "Attempted Category"], chunksize=65000
        ):
            counts[file.name].update(chunk.Label.value_counts().to_dict())
            labels = chunk.Label.str.strip().str.lower().map(LABELS)
            for label, g in chunk.loc[labels.notna() & (chunk["Attempted Category"] == -1)].groupby(
                labels
            ):
                # Sampling before expensive conversion is safe for this diagnostic's finite-case filter.
                g = g[names].copy()
                g["priority"] = rng.random(len(g))
                g["file"] = i
                g["row"] = g.index
                key = (year, int(label))
                pools[key] = pd.concat([pools.get(key), g.nlargest(8000, "priority")]).nlargest(
                    8000, "priority"
                )
        print("Scanned corrected", file.name, flush=True)
    chunks = []
    for (year, label), g in pools.items():
        g = g.copy()
        g[names] = g[names].apply(pd.to_numeric, errors="coerce").astype("float32")
        g = g.loc[np.isfinite(g[names]).all(axis=1)].copy()
        g["domain"], g["y"] = year, label
        chunks.append(g)
    df = pd.concat(chunks, ignore_index=True)
    x = df[names].to_numpy(dtype=np.float32, copy=True)
    x[x == 0] = 0
    key = pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    df["group"] = key
    df["part"] = np.where(key % 100 < 80, 0, 2)
    assert df.groupby("group").part.nunique().max() == 1
    return df, x, dict(features=names, counts=counts, sha256=hashes)


def evaluate(out):
    work = Path("data/corrected")
    files = [
        work / n for n in ["wednesday.csv", "Thursday-15-02-2018.csv", "Friday-16-02-2018.csv"]
    ]
    df, x, info = sample_files(files)
    df[["domain", "file", "row", "group", "part", "y"]].to_parquet(
        out / "corrected_manifest.parquet", index=False
    )
    years = ["2017", "2018"]
    labels = np.array([0, 1, 2, 4])
    group_sizes = df.groupby(["domain", "part", "y"]).size()
    assert len(group_sizes) == 16
    n_train = min(1000, int(group_sizes.xs(0, level="part").min())) // 2 * 2
    n_test = min(500, int(group_sizes.xs(2, level="part").min()))
    info.update(train_per_class=n_train, test_per_class=n_test)
    (out / "corrected_data.json").write_text(json.dumps(info, indent=2))
    tests = {y: cohort(df, y, 2, n_test, 101) for y in years}
    rows = []
    for seed in SEEDS:
        for arm in [*years, "pooled_matched"]:
            sources = years if arm == "pooled_matched" else [arm]
            idx = np.concatenate([cohort(df, y, 0, n_train // len(sources), seed) for y in sources])
            scaler = MinMaxScaler().fit(x[idx])
            tr = scaler.transform(x[idx])
            for rep in ["raw", "ae"]:
                model = fit_rep(rep, tr, seed)
                cloud = RandomForestClassifier(
                    n_estimators=64, max_depth=16, n_jobs=1, random_state=seed
                )
                cloud.fit(encode(rep, model, tr), df.y.iloc[idx])
                for target, ids in tests.items():
                    pred = cloud.predict(encode(rep, model, scaler.transform(x[ids])))
                    rows.append(
                        dict(
                            seed=seed,
                            train=arm,
                            domain=target,
                            representation=rep,
                            n_train=len(idx),
                            n_test=len(ids),
                            **scores(df.y.iloc[ids].to_numpy(), pred, labels),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "corrected_results.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        evaluate(Path(sys.argv[1]))
