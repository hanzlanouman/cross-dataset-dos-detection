"""Post hoc USB robustness check across the four remaining original CIC training seeds."""

import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
import torch

from review_fit import DOMAINS, SEEDS, cohort, encode, fit_rep, routing_threshold
from supervisor_external import evaluate, matrix


def check(actual, rows):
    if len(rows) != 1 or not np.array_equal(actual, json.loads(rows.confusion.iloc[0])):
        raise ValueError("Reconstructed CIC decision matrix differs from the archived result")


def panel(run, ext, source):
    meta = pd.read_parquet(run / "manifest.parquet")
    meta["domain"] = np.where(meta.file == 0, "2017", "2018")
    x = np.load(run / "features.npy", mmap_mode="r")
    y = meta.y.to_numpy()
    classes = np.arange(5)
    cal = np.concatenate([cohort(meta, d, 1, 0, 103) for d in DOMAINS])
    records = pd.read_csv(run / "classification.csv", dtype={"domain": str}).query(
        "task=='original5' and train=='pooled_matched' and view=='natural'"
    )
    routes = pd.read_csv(run / "routing.csv", dtype={"domain": str}).query(
        "task=='original5' and train=='pooled_matched' and view=='natural' and policy=='per_subtype'"
    )
    hybrids = pd.read_csv(run / "exploratory.csv", dtype={"domain": str}).query("task=='original5'")
    results = [pd.read_csv(ext / "external_scores.csv").assign(seed=11)]
    for seed in SEEDS[1:]:
        folder = ext / "replicates" / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        train = np.concatenate([cohort(meta, d, 0, 500, seed) for d in DOMAINS])
        s = MinMaxScaler().fit(x[train])
        tr = s.transform(x[train])
        encoder = fit_rep("ae", tr, seed)
        z = encode("ae", encoder, tr)

        def classifiers(inputs):
            rf = RandomForestClassifier(n_estimators=64, max_depth=16, n_jobs=1, random_state=seed)
            gate = LogisticRegression(class_weight="balanced", max_iter=500)
            return rf.fit(inputs, y[train]), gate.fit(inputs, y[train] != 0)

        raw, eg = classifiers(tr)
        cloud, lg = classifiers(z)
        ca = s.transform(x[cal])
        et = routing_threshold(eg.predict_proba(ca)[:, 1], y[cal], classes, "per_subtype")
        lt = routing_threshold(
            lg.predict_proba(encode("ae", encoder, ca))[:, 1], y[cal], classes, "per_subtype"
        )
        tree = DecisionTreeClassifier(max_depth=8, random_state=seed).fit(tr, y[train])
        for d in DOMAINS:
            ix = cohort(meta, d, 2, 0, 101)
            xx = s.transform(x[ix])
            zz = encode("ae", encoder, xx)
            a, b = raw.predict(xx), cloud.predict(zz)
            ef, lf = eg.predict_proba(xx)[:, 1] >= et, lg.predict_proba(zz)[:, 1] >= lt
            committed = records.query("domain==@d and seed==@seed")
            for model, rep, pred in [
                ("RF", "ae", b),
                ("RF", "raw", a),
                ("Tree", "raw", tree.predict(xx)),
            ]:
                check(
                    matrix(y[ix], pred), committed.query("model==@model and representation==@rep")
                )
            for rep, flags, pred in [("ae", lf, b), ("raw", ef, a)]:
                check(
                    matrix(y[ix], np.where(flags, pred, 0)),
                    routes.query("seed==@seed and domain==@d and representation==@rep"),
                )
            check(matrix(y[ix], np.where(ef, b, 0)), hybrids.query("seed==@seed and domain==@d"))
        for name, model in [
            ("edge", (s, encoder, lg, lt)),
            ("raw_gate", (eg, et)),
            ("cloud", cloud),
            ("raw_forest", raw),
            ("local_tree", tree),
        ]:
            joblib.dump(model, folder / (name + ".joblib"))
        np.save(folder / "fitted_groups.npy", meta.group.iloc[np.r_[train, cal]].unique())
        shutil.copyfile(run / "schema.json", folder / "schema.json")
        evaluate(folder, folder, source)
        results.append(pd.read_csv(folder / "external_scores.csv").assign(seed=seed))
        print("Verified CIC matrices and scored USB for seed", seed, flush=True)
    pd.concat(results, ignore_index=True).to_csv(ext / "external_seed_panel.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        panel(*map(Path, sys.argv[1:]))
