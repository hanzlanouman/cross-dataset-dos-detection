"""Paired, fixed-budget DoS transfer and routing experiments."""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from slowdos_rbf.autoencoder import TabularAutoencoder
from slowdos_rbf.rbfnn import RBFNNClassifier

SEEDS = [11, 23, 37, 53, 71]
DOMAINS = ["2017", "2018"]


def routing_threshold(scores, labels, classes, policy):
    # Highest cutoff meeting the empirical 99% sensitivity constraint, including ties.
    attacks = labels != 0
    groups = [attacks] if policy == "aggregate" else [labels == c for c in classes if c != 0]
    cutoffs = []
    for mask in groups:
        values = np.sort(scores[mask])
        if not len(values):
            raise ValueError("Missing calibration class")
        cutoffs.append(values[len(values) // 100])
    return float(min(cutoffs))


def encode(rep, model, x):
    if rep == "raw":
        return x
    if rep == "pca":
        return model.transform(x)
    with torch.inference_mode():
        return model(torch.from_numpy(x)).numpy()


def fit_rep(rep, x, seed):
    if rep == "raw":
        return None
    if rep == "pca":
        return PCA(10, svd_solver="full").fit(x)
    torch.manual_seed(seed)
    model = TabularAutoencoder(77, [64, 32], 10)
    data = torch.from_numpy(x)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(20):
        for idx in torch.randperm(len(x)).split(128):
            reconstruction, _ = model(data[idx])
            loss = (reconstruction - data[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.encoder.eval()


def scores(y, pred, classes):
    cm = np.bincount(5 * y.astype(int) + pred.astype(int), minlength=25).reshape(5, 5)
    sub = cm[np.ix_(classes, classes)]
    diag = sub.diagonal()
    recall = diag / sub.sum(axis=1)
    f1 = 2 * diag / np.maximum(1, sub.sum(axis=0) + sub.sum(axis=1))
    return dict(
        accuracy=diag.sum() / len(y),
        macro_f1=f1.mean(),
        binary_recall=1 - sub[1:, 0].sum() / sub[1:].sum(),
        worst_subtype_recall=recall[1:].min(),
        confusion=json.dumps(cm.tolist()),
        **{f"recall_{c}": v for c, v in zip(classes, recall)},
    )


def cohort(meta, domain, part, per_class, seed):
    pool = meta.loc[(meta.domain == domain) & (meta.part == part)]
    if per_class:
        return np.concatenate(
            [g.sample(n=per_class, random_state=seed).index for _, g in pool.groupby("y")]
        )
    return pool.sample(n=min(20000, len(pool)), random_state=seed).index.to_numpy()


def fit(out):
    torch.set_num_threads(1)
    raw = np.load(out / "features.npy", mmap_mode="r")
    meta = pd.read_parquet(out / "manifest.parquet")
    meta["domain"] = np.where(meta.file == 0, "2017", "2018")
    y = meta.y.to_numpy()
    rows, routes, probes = [], [], []
    for task in ["original5", "omit_disputed"]:
        frame = meta if task == "original5" else meta.loc[meta.y != 3]
        classes = np.sort(frame.y.unique())
        tests = {
            (d, v): cohort(frame, d, 2, 500 if v == "balanced" else 0, 101)
            for d in DOMAINS
            for v in ["balanced", "natural"]
        }
        cal = {d: cohort(frame, d, 1, 0, 103) for d in DOMAINS}
        for seed in SEEDS:
            for arm in [*DOMAINS, "pooled_matched", "pooled_full"]:
                sources = [arm] if arm in DOMAINS else DOMAINS
                train = np.concatenate(
                    [
                        cohort(frame, d, 0, 500 if arm == "pooled_matched" else 1000, seed)
                        for d in sources
                    ]
                )
                calibration = np.concatenate([cal[d] for d in sources])
                scaler = MinMaxScaler().fit(raw[train])
                x = scaler.transform(raw[train])
                for rep in ["raw", "pca", "ae"]:
                    base = dict(
                        task=task, seed=seed, train=arm, n_train=len(train), representation=rep
                    )
                    model = fit_rep(rep, x, seed)
                    z = encode(rep, model, x)
                    z_test = {
                        k: encode(rep, model, scaler.transform(raw[idx]))
                        for k, idx in tests.items()
                    }
                    if arm == "pooled_matched":
                        balanced_keys = [(d, "balanced") for d in DOMAINS]
                        domain_y = meta.domain.iloc[train].to_numpy()
                        probe = LogisticRegression(max_iter=500).fit(z, domain_y)
                        domain_acc = np.mean(
                            [(probe.predict(z_test[k]) == k[0]).mean() for k in balanced_keys]
                        )
                        probes.append(dict(**base, domain_accuracy=domain_acc))
                    models = dict(
                        RF=RandomForestClassifier(
                            n_estimators=64, max_depth=16, n_jobs=1, random_state=seed
                        ),
                        LightGBM=LGBMClassifier(
                            n_estimators=60,
                            num_leaves=31,
                            n_jobs=1,
                            verbosity=-1,
                            random_state=seed,
                        ),
                        RBFNN=RBFNNClassifier(
                            n_centers=128, random_state=seed, regularization=1e-5
                        ),
                    )
                    if rep == "raw":
                        models["Tree"] = DecisionTreeClassifier(max_depth=8, random_state=seed)
                    for name, clf in models.items():
                        clf.fit(z, y[train])
                        for (domain, view), idx in tests.items():
                            pred = clf.predict(z_test[domain, view])
                            rows.append(
                                dict(
                                    **base,
                                    model=name,
                                    domain=domain,
                                    view=view,
                                    n=len(idx),
                                    **scores(y[idx], pred, classes),
                                )
                            )
                    cloud = models["RF"]
                    gate = LogisticRegression(class_weight="balanced", max_iter=500).fit(
                        z, y[train] != 0
                    )
                    val_z = encode(rep, model, scaler.transform(raw[calibration]))
                    val_s = gate.predict_proba(val_z)[:, 1]
                    for policy in ["aggregate", "per_subtype"]:
                        threshold = routing_threshold(val_s, y[calibration], classes, policy)
                        for (domain, view), idx in tests.items():
                            latent = z_test[domain, view]
                            flagged = gate.predict_proba(latent)[:, 1] >= threshold
                            final = np.zeros(len(idx), dtype=int)
                            if flagged.any():
                                final[flagged] = cloud.predict(latent[flagged])
                            target = y[idx]
                            routes.append(
                                dict(
                                    **base,
                                    domain=domain,
                                    view=view,
                                    policy=policy,
                                    threshold=threshold,
                                    escalation=flagged.mean(),
                                    benign_local=(~flagged[target == 0]).mean(),
                                    gate_recall=flagged[target != 0].mean(),
                                    worst_gate_recall=min(
                                        flagged[target == c].mean() for c in classes[1:]
                                    ),
                                    **scores(target, final, classes),
                                )
                            )
                        if (task, seed, arm, rep, policy) == (
                            "original5",
                            11,
                            "pooled_matched",
                            "ae",
                            "per_subtype",
                        ):
                            joblib.dump((scaler, model, gate, threshold), out / "edge.joblib")
                            joblib.dump(cloud, out / "cloud.joblib")
                            np.save(out / "bench_rows.npy", tests["2018", "natural"])
                print(task, seed, arm, flush=True)
            pd.DataFrame(rows).to_csv(out / "classification.csv", index=False)
            pd.DataFrame(routes).to_csv(out / "routing.csv", index=False)
            pd.DataFrame(probes).to_csv(out / "domain_probe.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        fit(Path(sys.argv[1]))
