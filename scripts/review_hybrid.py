"""Exploratory gate on raw features, compute the AE only on escalated records."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

from review_fit import DOMAINS, SEEDS, cohort, encode, fit_rep, routing_threshold, scores


def evaluate(out):
    meta = pd.read_parquet(out / "manifest.parquet")
    meta["domain"] = np.where(meta.file == 0, "2017", "2018")
    raw = np.load(out / "features.npy", mmap_mode="r")
    y = meta.y.to_numpy()
    rows = []
    for task in ["original5", "omit_disputed"]:
        frame = meta if task == "original5" else meta.loc[meta.y != 3]
        classes = np.sort(frame.y.unique())
        calibration = np.concatenate([cohort(frame, d, 1, 0, 103) for d in DOMAINS])
        tests = {d: cohort(frame, d, 2, 0, 101) for d in DOMAINS}
        for seed in SEEDS:
            idx = np.concatenate([cohort(frame, d, 0, 500, seed) for d in DOMAINS])
            scaler = MinMaxScaler().fit(raw[idx])
            x = scaler.transform(raw[idx])
            model = fit_rep("ae", x, seed)
            gate = LogisticRegression(class_weight="balanced", max_iter=500).fit(x, y[idx] != 0)
            clf = RandomForestClassifier(n_estimators=64, max_depth=16, n_jobs=1, random_state=seed)
            clf.fit(encode("ae", model, x), y[idx])
            threshold = routing_threshold(
                gate.predict_proba(scaler.transform(raw[calibration]))[:, 1],
                y[calibration],
                classes,
                "per_subtype",
            )
            for d, ids in tests.items():
                inputs = scaler.transform(raw[ids])
                flag = gate.predict_proba(inputs)[:, 1] >= threshold
                pred = np.zeros(len(ids), dtype=int)
                if flag.any():
                    pred[flag] = clf.predict(encode("ae", model, inputs[flag]))
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        domain=d,
                        escalation=flag.mean(),
                        payload_bytes_per_flow=40 * flag.mean(),
                        **scores(y[ids], pred, classes),
                    )
                )
            if seed == 11 and task == "original5":
                joblib.dump((gate, threshold), out / "raw_gate.joblib")
                # The same scaler, encoder and RF must yield the same saved test decisions.
                frozen = joblib.load(out / "cloud.joblib")
                old_s, old_e, _, _ = joblib.load(out / "edge.joblib")
                check = raw[tests["2018"][:400]]
                assert np.allclose(
                    encode("ae", old_e, old_s.transform(check)),
                    encode("ae", model, scaler.transform(check)),
                )
                assert np.array_equal(
                    frozen.predict(encode("ae", model, scaler.transform(check))),
                    clf.predict(encode("ae", model, scaler.transform(check))),
                )
    pd.DataFrame(rows).to_csv(out / "exploratory.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        evaluate(Path(sys.argv[1]))
