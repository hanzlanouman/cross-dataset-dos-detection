"""Visualize the fitted bottleneck and quantify grouped uncertainty for a prespecified fit."""

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from review_fit import cohort, encode, routing_threshold


def diagnose(out):
    scaler, encoder, gate, threshold = joblib.load(out / "edge.joblib")
    meta = pd.read_parquet(out / "manifest.parquet")
    meta["domain"] = np.where(meta.file == 0, "2017", "2018")
    raw = np.load(out / "features.npy", mmap_mode="r")
    classes = np.sort(meta.y.unique())

    def predict(idx):
        return gate.predict_proba(encode("ae", encoder, scaler.transform(raw[idx])))[:, 1]

    cal = np.concatenate([cohort(meta, d, 1, 0, 103) for d in ("2017", "2018")])
    val_scores = predict(cal)
    aggregate = routing_threshold(val_scores, meta.y.iloc[cal].to_numpy(), classes, "aggregate")
    assert np.isclose(
        threshold,
        routing_threshold(val_scores, meta.y.iloc[cal].to_numpy(), classes, "per_subtype"),
    )
    rows = []
    for domain in ("2017", "2018"):
        idx = cohort(meta, domain, 2, 0, 101)
        score = predict(idx)
        labels = meta.y.iloc[idx].to_numpy()
        group = pd.factorize(meta.group.iloc[idx])[0]
        # Cluster bootstrap with paired routing decisions on the very same occurrences.
        rng = np.random.default_rng(4101)
        n = int(group.max()) + 1
        groups = np.arange(n)
        for b in range(500):
            w = np.bincount(rng.choice(groups, n), minlength=n)[group]
            recalls = []
            locals_ = []
            for cutoff in (aggregate, threshold):
                flagged = score >= cutoff
                locals_.append(np.average(~flagged, weights=w))
                rates = []
                for label in classes[1:]:
                    mask = labels == label
                    weight = w[mask]
                    if weight.sum():
                        rates.append(np.average(flagged[mask], weights=weight))
                recalls.append(min(rates) if len(rates) == len(classes) - 1 else np.nan)
            rows.append(
                dict(
                    domain=domain,
                    replicate=b,
                    groups=n,
                    delta_local=locals_[1] - locals_[0],
                    delta_worst_gate=recalls[1] - recalls[0],
                )
            )
    pd.DataFrame(rows).to_csv(out / "group_bootstrap.csv", index=False)
    idx = np.concatenate([cohort(meta, d, 2, 150, 205) for d in ("2017", "2018")])
    z = encode("ae", encoder, scaler.transform(raw[idx]))
    projected = TSNE(n_components=2, random_state=71, perplexity=30, init="pca").fit_transform(z)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, labels, title in zip(
        axes,
        [
            meta.domain.iloc[idx],
            meta.y.iloc[idx].map(
                {0: "Benign", 1: "GoldenEye", 2: "Hulk", 3: "SlowHTTPTest", 4: "Slowloris"}
            ),
        ],
        ["Dataset", "Recorded label"],
    ):
        for name in sorted(labels.unique()):
            points = projected[labels.to_numpy() == name]
            ax.scatter(points[:, 0], points[:, 1], s=6, alpha=0.55, label=name)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=8)
    fig.savefig(out / "domains.svg")
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(1):
        diagnose(Path(sys.argv[1]))
