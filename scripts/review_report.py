"""Validate experiment coverage and render a venue-neutral paper and its supporting tables."""

import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from review_fit import SEEDS


def table(frame):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.4f}"
        return str(x)

    lines = [
        list(frame.columns),
        ["---"] * len(frame.columns),
        *frame.itertuples(index=False, name=None),
    ]
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in lines)


def summary(frame, keys, metric):
    grouped = frame.groupby(keys, sort=False)[metric]
    return grouped.agg(mean="mean", sd="std").reset_index()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def report(out):
    dest = out / "paper"
    dest.mkdir(exist_ok=True)
    c = pd.read_csv(out / "classification.csv", dtype={"train": str, "domain": str})
    r = pd.read_csv(out / "routing.csv", dtype={"train": str, "domain": str})
    probes = pd.read_csv(out / "domain_probe.csv")
    data = json.loads((out / "data.json").read_text())
    manifest = pd.read_parquet(out / "manifest.parquet", columns=["group", "file", "part", "y"])
    manifest.groupby(["file", "part", "y"]).group.agg(["size", "nunique"]).to_csv(
        dest / "group_counts.csv"
    )
    bench = json.loads((out / "benchmark.json").read_text())
    assert set(c.seed) == set(r.seed) == set(SEEDS)
    assert len(c) == 1600 and len(r) == 960 and len(probes) == 30
    for frame, cols in [(c, ["model"]), (r, ["policy"])]:
        keys = ["task", "train", "representation", "domain", "view", *cols]
        assert frame.groupby(keys).seed.nunique().eq(5).all()
        assert not frame.duplicated(keys + ["seed"]).any()
        for row in frame.itertuples():
            cm = np.array(json.loads(row.confusion))
            assert np.isclose(cm.trace() / cm.sum(), row.accuracy)
            used = cm.sum(1) > 0
            assert np.isclose(
                (2 * cm.diagonal()[used] / (cm.sum(0) + cm.sum(1))[used]).mean(), row.macro_f1
            )
    route_keys = ["task", "train", "representation", "domain", "view", "seed"]
    paired = r.pivot(
        index=route_keys, columns="policy", values=["threshold", "escalation", "worst_gate_recall"]
    )
    assert (paired["threshold"]["per_subtype"] <= paired["threshold"]["aggregate"] + 1e-7).all()
    assert (paired["escalation"]["per_subtype"] >= paired["escalation"]["aggregate"] - 1e-7).all()
    main = c.query("task=='original5' and view=='balanced'")
    rf = main.query("model=='RF'")
    cross = main[
        (main.train != main.domain)
        & main.train.isin(["2017", "2018"])
        & (main.representation == "ae")
    ]
    rates = r.query("train=='pooled_matched' and representation=='ae' and view=='natural'").copy()
    rates["local"] = 1 - rates.escalation
    gate_table = (
        rates.groupby(["task", "domain", "policy"])[
            [
                "worst_gate_recall",
                "local",
                "benign_local",
                "binary_recall",
                "worst_subtype_recall",
                "macro_f1",
            ]
        ]
        .mean()
        .reset_index()
    )
    effect = rates.pivot(
        index=["task", "domain", "seed"],
        columns="policy",
        values=["worst_gate_recall", "local", "macro_f1"],
    )
    diff = (
        effect.xs("per_subtype", axis=1, level=1) - effect.xs("aggregate", axis=1, level=1)
    ).reset_index()
    diff.to_csv(dest / "paired_differences.csv", index=False)
    agg = summary(c, ["task", "train", "domain", "view", "representation", "model"], "macro_f1")
    agg.to_csv(dest / "classification_summary.csv", index=False)
    rs = (
        r.drop(columns=["confusion"])
        .groupby(["task", "train", "domain", "view", "representation", "policy"])
        .agg(
            {
                k: ["mean", "std"]
                for k in [
                    "threshold",
                    "escalation",
                    "gate_recall",
                    "worst_gate_recall",
                    "benign_local",
                    "binary_recall",
                    "worst_subtype_recall",
                    "macro_f1",
                ]
            }
        )
    )
    rs.to_csv(dest / "routing_summary.csv")
    counts = pd.read_csv(out / "counts.csv").pivot_table(
        index="file", columns="part", values="rows", aggfunc="sum"
    )
    counts.columns = ["Training", "Calibration", "Test"]
    counts.index = ["2017 Wednesday", "2018 Friday", "2018 Thursday"]
    counts.index.name = "Capture"
    arch = rf.groupby(["train", "domain", "representation"]).macro_f1.mean().unstack().reset_index()
    corrected = pd.read_csv(out / "corrected_results.csv", dtype={"domain": str, "train": str})
    assert len(corrected) == 60 and set(corrected.seed) == set(SEEDS)
    corrected_table = summary(corrected, ["train", "domain", "representation"], "macro_f1")
    corrected_info = json.loads((out / "corrected_data.json").read_text())
    probe_table = summary(probes, ["task", "representation"], "domain_accuracy")
    indexed = gate_table.set_index(["task", "domain", "policy"])
    a, b = [indexed.loc["original5", "2018", p] for p in ["aggregate", "per_subtype"]]
    external = pd.DataFrame(bench["rows"])
    timing = external.rename(
        columns={
            "median_batch_ms": "Median ms",
            "p95_batch_ms": "p95 ms",
            "p99_batch_ms": "p99 ms",
            "flows_per_second": "Flows/s",
            "application_bytes_per_flow": "Bytes/flow",
        }
    )
    timing = timing[["batch", "mode", "Median ms", "p95 ms", "p99 ms", "Flows/s", "Bytes/flow"]]
    hybrid = pd.read_csv(out / "exploratory.csv", dtype={"domain": str})
    assert len(hybrid) == 20
    baseline_routes = r.query(
        "train=='pooled_matched' and policy=='per_subtype' and view=='natural' and representation!='pca'"
    ).copy()
    baseline_routes["payload_bytes_per_flow"] = baseline_routes.escalation * np.where(
        baseline_routes.representation == "raw", 308, 40
    )
    hybrid["representation"] = "gate_before_encoder"
    routing_options = pd.concat([baseline_routes, hybrid], ignore_index=True)
    designs = (
        routing_options.query("task=='original5'")
        .groupby(["domain", "representation"])[["escalation", "payload_bytes_per_flow", "macro_f1"]]
        .mean()
        .reset_index()
    )
    tree_scores = (
        c.query(
            "task=='original5' and train=='pooled_matched' and view=='natural' and model=='Tree'"
        )
        .groupby("domain")
        .macro_f1.mean()
    )
    comparison = designs.set_index(["domain", "representation"])
    late = comparison.loc["2018", "ae"]
    early = comparison.loc["2018", "gate_before_encoder"]
    means = (
        diff.groupby(["task", "domain"])[["worst_gate_recall", "local", "macro_f1"]]
        .mean()
        .reset_index()
    )
    bootstrap = (
        pd.read_csv(out / "group_bootstrap.csv")
        .groupby("domain")
        .delta_worst_gate.agg(
            valid_replicates="count",
            lower=lambda v: v.quantile(0.025),
            upper=lambda v: v.quantile(0.975),
        )
        .reset_index()
    )
    shutil.copyfile(out / "domains.svg", dest / "domains.svg")
    x = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["worst_gate_recall", "local"],
        ["Lowest subtype gate recall", "Flows resolved locally"],
    ):
        for i, p in enumerate(["aggregate", "per_subtype"]):
            g = rates[(rates.task == "original5") & (rates.policy == p)].groupby("domain")[metric]
            ax.bar(
                x + (i - 0.5) * 0.32,
                100 * g.mean(),
                0.32,
                yerr=100 * g.std(),
                capsize=3,
                label=p.replace("_", " "),
            )
        ax.set_xticks(x, ["2017", "2018"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Percent")
        ax.set_title(title)
    axes[1].legend()
    fig.savefig(dest / "routing.svg")
    plt.close(fig)
    content = f"""# Calibrating a DoS flow cascade across datasets with repeated feature vectors

Author — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad

Co-Author — Hanzla Nouman

## Abstract

An edge gateway can classify some flows as benign locally and forward the remainder for subtype classification. We evaluate how the choice of recall constraint affects this decision across two CIC collection environments. We assign identical feature vectors to a common partition, fit representations only on training records, and compare calibration on all attacks with calibration on each attack subtype. In a fixed-budget pooled autoencoder and random forest experiment on the natural-prevalence 2018 holdout, the smallest subtype gate recall averaged {a.worst_gate_recall:.3f} under aggregate calibration and {b.worst_gate_recall:.3f} under subtype calibration. The corresponding local fractions were {a.local:.3f} and {b.local:.3f}. We report both directional transfer results, matched-size pooling controls, a disputed-label sensitivity analysis and a measured localhost cascade. The study evaluates completed flow records in two benchmark environments.

In an exploratory follow-up, applying the gate to raw features before compression lowered the 2018 forwarded fraction from {late.escalation:.3f} to {early.escalation:.3f} while increasing end-to-end macro-F1 from {late.macro_f1:.3f} to {early.macro_f1:.3f}. The architecture choice was informed by these holdouts. Validation on a fresh collection is needed.

## Motivation and related work

Alrashid et al. evaluated compressed flow features for HTTP DoS classification. Our questions concern directional transfer (RQ1), the contribution of representation and training composition (RQ2), routing under a subtype sensitivity constraint (RQ3), and the cost of a conditional implementation (RQ4). A missed attack at the first stage receives a benign label immediately. Pooling all attack labels when selecting the cutoff gives frequent attacks more influence over that decision. [Baseline paper](https://doi.org/10.3390/jcp6020064)

Cantone et al. studied the same dataset pair and observed severe degradation in their binary transfer experiments, including MCC below 0.5 for SlowHTTPTest across the evaluated cross-dataset classifiers. Their label task and metric differ from our five-class macro-F1. Tong et al. studied threshold selection with class-conditional error constraints. Our contribution concerns the empirical routing and transmission trade-off for a fixed multiclass cloud model under distribution shift. The calibration target is empirical and carries no finite-sample guarantee on a new environment. [Cross-dataset study](https://doi.org/10.1109/ACCESS.2024.3472907) · [Threshold selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)

## Data and experimental design

We used Wednesday of CICIDS2017 and February 15–16 of CSE-CIC-IDS2018. We retained benign, GoldenEye, Hulk, SlowHTTPTest and Slowloris labels, removed rows with nonfinite features and aligned 77 float32 features. Protocol is absent from the selected 2017 machine-learning CSV. Data availability and capture descriptions are provided by the dataset maintainers. [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) · [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html)

{table(counts.reset_index())}

Each exact feature vector maps deterministically to one global hash group and partition. Training used equal class counts. Each single-domain arm used 1,000 training records per class. Matched pooling used 500 per class per year and full pooling used 1,000. Both calibration and test draws were fixed before model fitting. For each year we evaluated a 20,000-occurrence random holdout draw and a balanced 500-per-class view of the same holdout. Seeds 11, 23, 37, 53 and 71 vary training samples and fitted models. Mean and sample SD across seeds characterize training variability on this fixed split.

MinMax scaling uses only the selected training rows, with clipping disabled. Representations comprise scaled raw features, PCA-10 and a symmetric 77–64–32–10 autoencoder trained for 20 epochs using Adam, MSE, batch size 128 and learning rate 0.001. Classifiers comprise a 64-tree forest of maximum depth 16, LightGBM with 60 rounds and 31 leaves, a 128-center Gaussian RBF with sigma 1.5 and ridge 1e-5, and a depth-eight raw decision tree. Hyperparameters were fixed across repetitions. The classifier in the conditional cascade is the RF.

The edge computes the scaled vector, encodes it and applies a balanced logistic regression. Scores at or above the cutoff trigger cloud classification. Other flows receive a benign prediction. The aggregate rule chooses the highest cutoff preserving at least 99% empirical recall over calibration attacks. The subtype rule computes that cutoff per attack class and uses their minimum. Only the training domains supply calibration data. All thresholds are frozen before test scoring. Single-domain arms train independent scalers, representations and classifiers.

## RQ1. Transfer between years

Balanced target macro-F1 below uses the source-fitted AE. SD is across the five training seeds. The supplement includes confusion counts and all per-class recalls for each model, direction and seed.

{table(summary(cross, ["train", "domain", "model"], "macro_f1"))}

## RQ2. Representation and training composition

Mean balanced-test RF macro-F1 uses exactly the same target records across arms. Matched pooling holds the total number of training occurrences fixed. Full pooling measures the effect of using all budgeted records from both environments.

{table(arch)}

With this fixed training budget, RF on raw inputs achieved higher macro-F1 than RF on AE latents in both transfer directions. Under matched pooling the raw-feature RF also scored higher on both represented domains. The data support a compression trade-off. They give little reason to introduce this AE solely to improve classification.

On the separately re-extracted and relabeled releases we repeated raw-feature and AE forest comparisons for benign, GoldenEye, Hulk and Slowloris. We excluded attempted and unsupported labels and sampled up to 8,000 occurrences per class per year by random priority before finite-value filtering. The 77 corresponding corrected fields omit the two new directional RST fields. We grouped identical feature vectors across both years before the 80/20 hash split. Each training arm used {corrected_info["train_per_class"]} records per class and each balanced test year used {corrected_info["test_per_class"]} per class. These acquisition days overlap the original study. This sensitivity analysis varies extraction, labeling and cohort construction together.

{table(corrected_table)}

A linear probe trained on the matched pooled training representations predicted the year on equally sized class-balanced holdouts from both years. Chance accuracy is 0.5. Higher probe accuracy indicates that year can be decoded from the representation.

{table(probe_table)}

![Same held-out t-SNE coordinates colored by year and by class](domains.svg)

## RQ3. Subtype recall and local routing

The table reports five-seed means for the matched pooled AE/RF cascade on capture-prevalence samples. Worst gate recall measures whether each subtype reaches the cloud. Final binary recall counts any attack diagnosis. Worst subtype recall measures correct subtype identification after the cloud decision. The four-class arm retrains after excluding the disputed SlowHTTPTest label from both years. It uses the original data releases.

{table(gate_table)}

![Mean and SD for the two calibration rules on five-class natural-prevalence holdouts](routing.svg)

Mean paired changes below subtract aggregate calibration from subtype calibration. Larger local fractions indicate fewer forwarded flows. A more permissive gate can help an attack reach the cloud even when the cloud subsequently misclassifies the subtype.

{table(means)}

For the prespecified seed-11 fit, a paired bootstrap sampled exact feature groups with replacement within each test year (500 repetitions). The intervals below describe sensitivity of the difference in lowest subtype gate recall to group composition. Replicates missing a subtype are excluded and counted. Dependence between different vectors from one session remains possible.

{table(bootstrap)}

## Exploratory experiment. Gate before encoding

The raw-feature gate forwarded substantially fewer flows in the primary experiment. After inspecting those holdouts, we moved the logistic gate ahead of the encoder, trained it on scaled raw features, then computed and transmitted the latent only for flagged records. We retained the same cloud AE/RF and calibration rule. The following five-seed means use the fixed pooled budget and capture-prevalence holdouts. Payload bytes here count forwarded float32 values only. The next experiment measures the complete application frames.

{table(designs)}

The early gate and the fully raw cascade make the same routing decision. Their cloud classifiers receive different representations. This comparison separates the cost of transmitting a latent from the accuracy cost of classifying that latent. The architecture decision was informed by these test captures. Its performance on a fresh collection remains an open question.

## RQ4. Size, latency and communication

A separate TCP process on the same workstation classified each escalated vector. Both paths started from the same completed flow records. The always-cloud baseline transmitted 77 float32 features and performed encoding at the server. The cascade performed encoding once at the client and transmitted 10 float32 features for each escalated record. Both returned one byte per remote decision. Application-byte measurements include the request frame and replies. Network-layer headers, flow acquisition time and gateway power fall outside this measurement. The stored edge bundle including scaler, encoder, logistic gate and threshold occupies {bench["edge_bundle_bytes"]:,} bytes. The RF alone occupies {bench["cloud_classifier_bytes"]:,} bytes.

Measurements use the seed-11 five-class matched pooled model and subtype threshold on the 2018 capture-prevalence holdout. Eight warm-up batches precede each timed configuration. Batch-1 rows describe response latency. Larger batches describe throughput under serial request/reply. All timed decisions were checked against offline predictions. Host details are in benchmark.json.

{table(timing)}

The early-gate bundle occupies {bench["hybrid_bundle_bytes"]:,} bytes including the schema. The depth-eight tree runs entirely locally. Its five-seed mean macro-F1 on the same capture-prevalence holdouts was {tree_scores["2017"]:.3f} in 2017 and {tree_scores["2018"]:.3f} in 2018. Batch-128 latency in the table is per batch. The benchmark ran on a Windows workstation with {bench["logical_processors"]} logical processors.

Kuo and Wu report 26.66 microseconds per flow averaged over a large batch evaluation on Cortex-A53 hardware (Table 16). Their data, first-stage policy, device and measurement boundaries differ. Both measurement regimes should be specified when comparing edge systems. [Two-stage edge IDS study](https://doi.org/10.32604/cmc.2026.076767)

## Limitations and data availability

The corrected 2018 analysis reports that the scheduled SlowHTTPTest activity failed to produce the intended behavior. The original labeled balanced sample contained 45 distinct feature vectors for 10,990 such occurrences. This limits interpretation of recall for that label as successful attack detection. Retraining without the disputed label assesses sensitivity to its inclusion. Further validation requires independently verified traffic. [Corrected capture analysis](https://intrusion-detection.distrinet-research.be/CNS2022/CSECICIDS2018.html)

The group split controls exact feature-vector overlap. In the entire cleaned original 2018 SlowHTTPTest class, only 38 distinct vectors entered training, nine entered calibration and eight entered test. This makes uncertainty about independent attack patterns much larger than the occurrence count suggests. Distinct vectors from shared hosts, sessions and scheduled attack windows may remain correlated. The two years represent only two environments. Source-only results describe transfer between them. Pooled results describe represented-domain performance. Repeated training seeds do not provide independent environment replications. Natural prevalence describes the selected capture days and can differ from production. Localhost timings describe the recorded workstation and exclude physical gateway, wide-area transport and flow completion delays.

## Conclusion

Calibrating against the least well-served subtype increased the fraction of that subtype reaching the cloud on the five-class samples. The observed gain largely disappeared after removing the disputed label. The exploratory early gate reduced forwarding and improved macro-F1 over encoding before routing in both represented environments. A raw-feature cloud forest achieved still higher macro-F1 at the cost of transmitting 77 values per forwarded flow. These comparisons identify where compression trades classification quality for transmission cost. A frozen evaluation on an independent capture would test whether the early-gate result transfers.

The experiment entry point is scripts/review_study.ps1. The accompanying archive contains the experiment scripts, dependency lock, input digests, feature order, counts, full score tables, paired differences and platform measurements. Public dataset access is provided above.
"""
    (dest / "PAPER.md").write_text(content, encoding="utf-8")
    files = [
        out / name
        for name in [
            "data.json",
            "counts.csv",
            "classification.csv",
            "routing.csv",
            "domain_probe.csv",
            "benchmark.json",
            "group_bootstrap.csv",
            "schema.json",
            "corrected_results.csv",
            "corrected_data.json",
            "exploratory.csv",
        ]
    ]
    root_files = [
        *sorted(Path("scripts").glob("review_*")),
        Path("requirements-lock.txt"),
        Path("experiments/cic-protocol.md"),
        Path("scripts/common.ps1"),
        Path("scripts/setup.ps1"),
        Path("README.md"),
        *sorted(Path("configs").glob("*.yaml")),
        Path("tests/test_review_protocol.py"),
        Path("pyproject.toml"),
        *sorted(Path("src/slowdos_rbf").glob("*.py")),
    ]
    with zipfile.ZipFile(dest / "supplement.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, "results/" + file.name)
        for file in root_files:
            archive.write(file, file.as_posix())
        for file in dest.glob("*.csv"):
            archive.write(file, "results/" + file.name)
    manifest = dict(
        input_rows=data["rows"],
        classification_rows=len(c),
        routing_rows=len(r),
        python=platform.python_version(),
        sources={str(p): digest(p) for p in root_files},
        results={p.name: digest(p) for p in files},
        split_manifest_sha256=digest(out / "manifest.parquet"),
        corrected_split_manifest_sha256=digest(out / "corrected_manifest.parquet"),
    )
    (dest / "provenance.json").write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(dest / "supplement.zip", "a", zipfile.ZIP_DEFLATED) as archive:
        archive.write(dest / "provenance.json", "results/provenance.json")
    print(dest.resolve())


if __name__ == "__main__":
    report(Path(sys.argv[1]))
