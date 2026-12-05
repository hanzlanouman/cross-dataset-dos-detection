"""Evaluate the frozen CIC seed-11 prototype on the official USB-IDS-1 test release."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
import torch

from review_fit import cohort, encode


URL = "https://idsdata.ding.unisannio.it/datasets/USBIDS1TTV/USB-IDS-1-TEST.csv.gz"
FAMILY = {"BENIGN": 0, "Hulk": 2, "Slowhttptest": 3, "Slowloris": 4}
WIDTH = {"Always cloud": 77, "Late gate": 10, "Early gate": 10, "Raw cascade": 77, "Local tree": 0}
ALIASES = {
    "Dst Port": "Destination Port",
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "CWR Flag Count": "CWE Flag Count",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}
for direction in ["Fwd", "Bwd"]:
    for src, dst in [
        ("Bytes/Bulk Avg", "Avg Bytes/Bulk"),
        ("Packet/Bulk Avg", "Avg Packets/Bulk"),
        ("Bulk Rate Avg", "Avg Bulk Rate"),
    ]:
        ALIASES[f"{direction} {src}"] = f"{direction} {dst}"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matrix(y, pred):
    return np.bincount(5 * y.astype(int) + pred.astype(int), minlength=25).reshape(5, 5)


def freeze(run, output):
    """Reconstruct only the raw comparator and check it on the original CIC holdouts."""
    meta = pd.read_parquet(run / "manifest.parquet")
    meta["domain"] = np.where(meta.file == 0, "2017", "2018")
    years = ["2017", "2018"]
    train = np.concatenate([cohort(meta, year, 0, 500, 11) for year in years])
    cal = np.concatenate([cohort(meta, year, 1, 0, 103) for year in years])
    features = np.load(run / "features.npy", mmap_mode="r")
    scaler, _, _, _ = joblib.load(run / "edge.joblib")
    forest = RandomForestClassifier(n_estimators=64, max_depth=16, random_state=11, n_jobs=1)
    forest.fit(scaler.transform(features[train]), meta.y.iloc[train])
    scores = pd.read_csv(run / "classification.csv", dtype={"domain": str})
    records = scores.query(
        "task=='original5' and representation=='raw' and model=='RF' "
        "and train=='pooled_matched' and seed==11"
    )
    assert len(records) == 4
    for record in records.itertuples():
        rows = cohort(meta, record.domain, 2, 500 if record.view == "balanced" else 0, 101)
        pred = forest.predict(scaler.transform(features[rows]))
        assert np.array_equal(
            matrix(meta.y.iloc[rows].to_numpy(), pred), json.loads(record.confusion)
        )
    joblib.dump(forest, output / "raw_forest.joblib")
    np.save(output / "fitted_groups.npy", meta.group.iloc[np.r_[train, cal]].unique())


def metrics(cm, routed, mode):
    supports = cm.sum(axis=1)
    present = np.array(sorted(FAMILY.values()))
    diag = cm.diagonal()
    return dict(
        n=int(cm.sum()),
        macro_f1=np.mean(2 * diag[present] / (supports + cm.sum(axis=0))[present]),
        accuracy=diag.sum() / cm.sum(),
        escalation=routed.sum() / cm.sum(),
        payload_bytes=4 * WIDTH[mode] * routed.sum() / cm.sum(),
        benign_fpr=1 - diag[0] / supports[0],
        binary_recall=1 - cm[1:, 0].sum() / supports[1:].sum(),
        **{f"recall_{label}": diag[i] / supports[i] for label, i in FAMILY.items()},
        **{f"route_{label}": routed[i] / supports[i] for label, i in FAMILY.items()},
        confusion=json.dumps(cm.tolist()),
        forwarded=json.dumps(routed.tolist()),
    )


def evaluate(run, output, csv):
    schema = json.loads((run / "schema.json").read_text())
    names = schema["features"]
    header = pd.read_csv(csv, nrows=0).columns
    mapping = {name: ALIASES.get(name, name) for name in header if ALIASES.get(name, name) in names}
    if len(mapping) != 77 or set(mapping.values()) != set(names):
        raise ValueError("USB schema differs from the frozen 77-feature schema")
    scaler, encoder, late_gate, late_cut = joblib.load(run / "edge.joblib")
    raw_gate, early_cut = joblib.load(run / "raw_gate.joblib")
    cloud = joblib.load(run / "cloud.joblib")
    tree = joblib.load(run / "local_tree.joblib")
    forest = joblib.load(output / "raw_forest.joblib")
    groups = np.load(output / "fitted_groups.npy")
    counts, rejected, overlap = Counter(), Counter(), Counter()
    outside = np.zeros(len(names), dtype=np.int64)
    any_outside = 0
    matrices = defaultdict(lambda: np.zeros((5, 5), dtype=np.int64))
    routed = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    for chunk in pd.read_csv(csv, usecols=[*mapping, "Label"], chunksize=50000):
        counts.update(chunk.Label.value_counts().to_dict())
        labels = chunk.Label.str.split("-").str[0].map(FAMILY)
        frame = chunk.loc[labels.notna()].rename(columns=mapping)[names]
        frame = frame.apply(pd.to_numeric, errors="coerce").astype("float32")
        valid = np.isfinite(frame).all(axis=1)
        rejected.update(chunk.Label.loc[frame.index[~valid]].value_counts().to_dict())
        frame = frame.loc[valid].copy()
        if frame.empty:
            continue
        frame[frame == 0] = 0
        y = labels.loc[frame.index].to_numpy(dtype=int)
        seen = pd.util.hash_pandas_object(frame, index=False).isin(groups).to_numpy()
        overlap.update(chunk.Label.loc[frame.index[seen]].value_counts().to_dict())
        values = frame.to_numpy()
        beyond = (values < scaler.data_min_) | (values > scaler.data_max_)
        outside += beyond.sum(axis=0)
        any_outside += int(beyond.any(axis=1).sum())
        x = scaler.transform(values)
        z = encode("ae", encoder, x)
        ae_pred = cloud.predict(z)
        late = late_gate.predict_proba(z)[:, 1] >= late_cut
        early = raw_gate.predict_proba(x)[:, 1] >= early_cut
        decisions = {
            "Always cloud": (np.ones(len(y), bool), ae_pred),
            "Late gate": (late, np.where(late, ae_pred, 0)),
            "Early gate": (early, np.where(early, ae_pred, 0)),
            "Raw cascade": (early, np.where(early, forest.predict(x), 0)),
            "Local tree": (np.zeros(len(y), bool), tree.predict(x)),
        }
        for mode, (flag, pred) in decisions.items():
            for subset, keep in [("all", np.ones(len(y), bool)), ("no_fit_overlap", ~seen)]:
                matrices[subset, mode] += matrix(y[keep], pred[keep])
                routed[subset, mode] += np.bincount(y[keep & flag], minlength=5)
    if {label.split("-")[0] for label in counts} != {*FAMILY, "TCPFlood"}:
        raise ValueError("Unexpected family names in USB test file")
    results = [
        dict(subset=k[0], mode=k[1], **metrics(cm, routed[k], k[1])) for k, cm in matrices.items()
    ]
    pd.DataFrame(results).to_csv(output / "external_scores.csv", index=False)
    pd.DataFrame({"feature": names, "outside_fit_range": outside}).to_csv(
        output / "external_range_counts.csv", index=False
    )
    info = dict(
        url=URL,
        sha256=digest(csv),
        mapping=mapping,
        labels=schema["labels"],
        counts=counts,
        nonfinite=rejected,
        fit_overlap=overlap,
        rows_outside_fit_range=any_outside,
        late_threshold=late_cut,
        early_threshold=early_cut,
        files={
            p.name: digest(p)
            for p in [
                run / "edge.joblib",
                run / "cloud.joblib",
                run / "raw_gate.joblib",
                run / "local_tree.joblib",
                output / "raw_forest.joblib",
                output / "fitted_groups.npy",
            ]
        },
    )
    (output / "external_provenance.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if args.stage == "freeze":
            freeze(args.run, args.output)
        else:
            if args.csv is None:
                parser.error("score requires --csv")
            evaluate(args.run, args.output, args.csv)
