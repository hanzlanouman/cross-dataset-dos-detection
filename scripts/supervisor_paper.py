"""Generate the supervisor manuscript and numerical appendix from saved, paired evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BYLINE = "Author — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad\n\nCo-Author — Hanzla Nouman"


def md_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows]
    )


def avg(series):
    return f"{series.mean():.3f} ± {series.std():.3f}"


def pct(value):
    return f"{100 * value:.1f}%"


def build(run, ext, dest):
    dest.mkdir(parents=True, exist_ok=True)

    def load(name):
        return pd.read_csv(run / name, dtype={"train": str, "domain": str})

    c, r, h = (load(f) for f in ["classification.csv", "routing.csv", "exploratory.csv"])
    corrected, probe = load("corrected_results.csv"), load("domain_probe.csv")
    usb = pd.read_csv(ext / "external_scores.csv")
    info = json.loads((ext / "external_provenance.json").read_text())
    bench = json.loads((run / "benchmark.json").read_text())
    natural = c.query("view=='natural' and task=='original5' and train=='pooled_matched'")
    cl = c.query("view=='balanced' and task=='original5'")
    rt = r.query("view=='natural' and train=='pooled_matched'")
    early = h.query("task=='original5'")
    usb_all = usb.query("subset=='all'").set_index("mode")
    eb, lb = usb_all.loc["Early gate"], usb_all.loc["Late gate"]
    labels = ["Benign", "GoldenEye", "Hulk", "SlowHTTPTest", "Slowloris"]
    paper = []
    append = paper.append

    def page(title):
        append("<!-- page -->")
        append("## " + title)

    def caption(text):
        append("### " + text)

    late_cic = rt.query("task=='original5' and policy=='per_subtype' and representation=='ae'")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 1.95), layout="constrained")
    for ax, metric, title in zip(
        axes, ["escalation", "macro_f1"], ["Fraction forwarded", "End-to-end macro-F1"]
    ):
        x = np.arange(3)
        for offset, group, extrow, label, color in [
            (-0.18, late_cic, lb, "Late gate", "#386684"),
            (0.18, early, eb, "Early gate", "#b76032"),
        ]:
            values = [group.loc[group.domain == year, metric].mean() for year in ["2017", "2018"]]
            ax.bar(x + offset, [*values, extrow[metric]], 0.34, label=label, color=color)
        ax.set_xticks(x, ["CIC 2017", "CIC 2018", "USB"])
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=7
    )
    fig.savefig(dest / "gate_transfer.svg")
    fig.savefig(dest / "gate_transfer.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.6, 1.65), layout="constrained")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for y, row in [
        (0.78, ["77 scaled\nfeatures", "Encode", "Gate on 10", "Send 10", "Cloud RF"]),
        (0.30, ["77 scaled\nfeatures", "Gate on 77", "Encode", "Send 10", "Cloud RF"]),
    ]:
        positions = [0.16, 0.35, 0.54, 0.72, 0.9]
        ax.text(0.01, y, "Late" if y > 0.5 else "Early", va="center", fontsize=10, weight="bold")
        for j, (pos, title) in enumerate(zip(positions, row)):
            ax.text(
                pos,
                y,
                title,
                ha="center",
                va="center",
                fontsize=9,
                bbox={"boxstyle": "round,pad=.30", "facecolor": "#edf3f6", "edgecolor": "#66828e"},
            )
            if j:
                ax.annotate(
                    "",
                    (pos - 0.065, y),
                    (positions[j - 1] + 0.067, y),
                    arrowprops={"arrowstyle": "->", "color": "#465965"},
                )
            if "Gate" in title:
                ax.annotate(
                    "below cutoff: benign",
                    (pos, y - 0.11),
                    (pos, y - 0.23),
                    ha="center",
                    va="center",
                    fontsize=7,
                    arrowprops={"arrowstyle": "-", "color": "#465965"},
                )
    fig.savefig(dest / "routing_design.svg")
    fig.savefig(dest / "routing_design.png", dpi=220)
    plt.close(fig)

    append("# Routing and compression for denial of service detection across three flow benchmarks")
    append(BYLINE)
    append("Unpublished research manuscript  |  19 November 2026")
    append("## Abstract")
    append(
        f"A gateway can classify a flow as benign or forward it for attack classification. We ask whether it should make that decision before or after compressing 77 flow statistics into ten values. We compared the two processing orders on CICIDS2017 and CSE-CIC-IDS2018, keeping identical feature vectors in a common partition. Across five fits trained on both environments, routing before compression reduced forwarding from 94.8% to 43.9% on the 2017 holdout and from 81.6% to 32.2% on the 2018 holdout. Macro-F1 rose from 0.767 to 0.830 and from 0.937 to 0.975, respectively. Calibrating the gate per attack subtype also improved the weakest subtype’s forwarding recall, although most of that gain disappeared after removing a disputed label. We froze the prototype and tested {int(eb.n):,} supported records from the independent USB-IDS-1 release. Both compressed cascades forwarded over 99.8% of flows and scored about 0.013 macro-F1. A cascade sending raw features reached {usb_all.loc['Raw cascade', 'macro_f1']:.3f}, and a local decision tree reached {usb_all.loc['Local tree', 'macro_f1']:.3f}. The substantial CIC routing gains did not carry over to the independent acquisition."
    )
    append("## Research questions")
    append(
        "RQ1 asks how accurately a model trained in one CIC environment predicts attack subtypes in the other. RQ2 asks what compression contributes at a fixed training budget. RQ3 asks how protecting the weakest subtype during calibration changes routing and final classification. RQ4 asks what moving that gate changes in classification quality, transmitted bytes and decision time, including how a frozen design behaves in an independent collection."
    )
    append(
        "The contribution is an empirical comparison of routing and compression order, with a common cloud classifier, matched training budgets and a measured communication path. A negative transfer result matters operationally because a flow classified as benign at the gateway receives no subsequent review."
    )
    append("![Comparison of gate placement](gate_transfer.svg)")
    append(
        "Figure 1. CIC bars average five fits evaluated in represented environments. USB bars evaluate the frozen seed-11 model on the independent acquisition."
    )
    page("1  Published baseline and experimental lineage")
    append(
        "Alrashid, Alwadi and Abu Al-Haija studied HTTP denial-of-service recognition from CICIDS2017 flows [1]. Their autoencoder produced ten features for a random forest (RF), LightGBM or radial basis function neural network (RBFNN). Their accuracy estimates concern a within-year experiment. Our historical reproduction used the corresponding 2017 task. The revised study changes the split, training budget and model settings. Its scores answer different questions."
    )
    historical_file = Path("evidence/historical/classifier_metrics.json")
    if not historical_file.is_file():
        historical_file = Path("artifacts/runs/jcp-rbf-main/data/classifier_metrics.json")
    historical = json.loads(historical_file.read_text())
    append(
        "Figure 3 in the published paper shows a 77–128–64–10 encoder and mirrored decoder, with up to 50 epochs, batch size 64 and early stopping. The local reproduction used a narrower 77–64–32–10 encoder. It reproduced the task and three classifier families with different hidden widths. The revision retains the narrower encoder and fixes training at 20 epochs for all comparison arms."
    )
    caption("Table 1. Accuracy on the historical CICIDS2017 task")
    append(
        md_table(
            ["AE classifier", "Published [1], Table 7", "Local reproduction"],
            [
                [k, a, f"{100 * historical[n]['metrics']['accuracy']:.2f}%"]
                for k, n, a in [
                    ("RBFNN", "RBFNN", "98.27%"),
                    ("RF", "RandomForest", "99.39%"),
                    ("LightGBM", "LightGBM", "99.39%"),
                ]
            ],
        )
    )
    append(
        "The published abstract gives 99.43% for RF. Table 1 uses the body’s Table 7 consistently. The local reproduction used 5,499 test occurrences and the historical preprocessing and tuning procedure. A later audit found 388 of those occurrences had exact 77-feature matches in training. On the historical 2018 split the equivalent figure was 3,075 of 10,990. Agreement with the published accuracy therefore motivates a more demanding evaluation."
    )
    append(
        "Cantone, Marrocco and Bria observed poor cross-dataset transfer for CIC-based detectors, including SlowHTTPTest binary Matthews correlation coefficients below 0.5 in their cross-dataset comparison [2]. Engelen et al. and Liu et al. documented flow reconstruction and labeling errors [3, 4]. We evaluate both the original label task and a four-class corrected-release sensitivity analysis."
    )
    append(
        "Distributed inference with local exits predates this study [5]. Tong et al. formalized classification under error constraints [6]. Kuo and Wu report two-stage edge intrusion detection timings on a Raspberry Pi [7]. Our comparison asks where a one-sided benign decision belongs relative to a ten-feature encoder, and measures the consequences with the same target records. The literature values use different labels or measurement boundaries and provide context for the within-study comparisons."
    )
    page("2  Cohorts and model fitting")
    append(
        "The original cohort comprises 2,780,517 finite records from Wednesday of CICIDS2017 and February 15–16 of CSE-CIC-IDS2018 [8, 9]. The five classes are benign, GoldenEye, Hulk, SlowHTTPTest and Slowloris. We harmonized field names, removed a duplicated header-length column and retained 77 float32 measurements. Protocol is absent from the 2017 machine-learning CSV. Training and inference use completed flow records."
    )
    caption("Table 2. Capture-prevalence test support in the fixed five-class draws")
    supports = []
    for year, g in natural.query("model=='RF' and representation=='ae' and seed==11").groupby(
        "domain"
    ):
        support = np.array(json.loads(g.confusion.iloc[0])).sum(axis=1)
        supports.append([year, *[f"{v:,}" for v in support]])
    append(md_table(["Year", *labels], supports))
    append(
        "We normalized signed zero and assigned identical unscaled vectors across files to a common hash group. A deterministic hash partition assigns roughly 70% of groups to training, 15% to calibration and 15% to testing. The natural evaluation draws 20,000 occurrences per year from that test partition. The balanced evaluation draws 500 per class from the same partition. These views can overlap. A single-domain arm fits 1,000 rows per class. Matched pooling uses 500 per class per year and full pooling uses 1,000 per class per year. Calibration uses up to 20,000 rows per represented year. Target test labels enter only evaluation."
    )
    append(
        "Each arm fits a MinMax scaler on its own training sample, with clipping disabled. Inputs are scaled raw features, ten full-SVD principal components (PCA), or ten latent features from a symmetric 77–64–32–10 autoencoder (AE) with mirrored decoder. The AE uses Adam, mean squared reconstruction error, learning rate 0.001, batch 128 and 20 epochs. The RF has 64 trees with depth capped at 16. LightGBM uses 60 rounds and 31 leaves. The Gaussian RBFNN has 128 centers, bandwidth 1.5 and ridge penalty 0.00001. The local decision tree has maximum depth eight."
    )
    append(
        "Seeds 11, 23, 37, 53 and 71 vary training samples and fits on one fixed partition. Tables with ± report arithmetic mean and sample standard deviation across these five repeats. Macro-F1 equally weights the supported true classes. Attack recall counts any nonbenign prediction as detection. Subtype recall requires the correct class. Benign false-positive rate counts benign records assigned an attack label."
    )
    page("3  Directional transfer and representation")
    caption("Table 3. Balanced original-label macro-F1 for the AE classifiers")
    cross = cl.query("representation=='ae' and train!=domain and train in ['2017','2018']")
    append(
        md_table(
            ["Training → test", "RF", "LightGBM", "RBFNN"],
            [
                [
                    f"{train} → {year}",
                    *[avg(g.loc[g.model == m, "macro_f1"]) for m in ["RF", "LightGBM", "RBFNN"]],
                ]
                for (train, year), g in cross.groupby(["train", "domain"])
            ],
        )
    )
    caption("Table 4. RF mean macro-F1 at fixed target support")
    rows = []
    for (train, year), g in cl.query("model=='RF'").groupby(["train", "domain"]):
        rows.append(
            [
                train.replace("pooled_matched", "Pool matched").replace("pooled_full", "Pool full"),
                year,
                *[
                    f"{g.loc[g.representation == m, 'macro_f1'].mean():.3f}"
                    for m in ["raw", "pca", "ae"]
                ],
            ]
        )
    append(md_table(["Training", "Test", "Raw 77", "PCA 10", "AE 10"], rows))
    append(
        "For the original labels, PCA had the highest RF macro-F1 from 2017 to 2018. Raw features led from 2018 to 2017 and on both matched-pool holdouts. The 2017-to-2018 AE RBFNN mean had substantial between-seed variability. Per-class transfer recalls for all three AE classifiers appear in the numerical appendix."
    )
    caption("Table 5. Corrected releases, four supported classes, balanced RF macro-F1")
    append(
        md_table(
            ["Training → test", "Raw 77", "AE 10"],
            [
                [
                    f"{train.replace('pooled_matched', 'Pool matched')} → {year}",
                    *[avg(g.loc[g.representation == m, "macro_f1"]) for m in ["raw", "ae"]],
                ]
                for (train, year), g in corrected.groupby(["train", "domain"])
                if train != year
            ],
        )
    )
    append(
        "We repeated the RF analysis on independently re-extracted and relabeled versions of the same three capture days [4]. We retained benign, GoldenEye, Hulk and Slowloris and excluded attempted categories. Up to 8,000 rows per class and year were sampled by random priority before finite filtering. A global 80/20 exact-vector group split supplied 1,000 training rows per class in each arm and 500 per class in each test year. Extraction, labels and cohort construction change together. The directional asymmetry persisted, with raw RF ahead of AE RF on each corrected transfer."
    )
    page("4  What the routing constraint protects")
    append(
        "The edge uses a balanced logistic regression to score each flow. A score at or above the cutoff forwards the flow. Any lower score produces a final benign prediction. To target 99% empirical gate recall, sort calibration attack scores in ascending order and take the value at zero-based index floor(n/100). The aggregate rule uses all attacks. The subtype rule computes the cutoff for each attack class and takes the minimum, producing one frozen operational cutoff. Equality is forwarded. This constraint bounds calibration misses and makes no guarantee about a new capture."
    )
    caption("Table 6. Matched pooled AE gate on the capture-prevalence draws")
    gates = []
    for (task, year, policy), g in rt.query("representation=='ae'").groupby(
        ["task", "domain", "policy"]
    ):
        gates.append(
            [
                "Five" if task == "original5" else "Four",
                year,
                "Pooled" if policy == "aggregate" else "Subtype",
                pct(g.worst_gate_recall.mean()),
                pct(1 - g.escalation.mean()),
                pct(g.benign_local.mean()),
                pct(g.binary_recall.mean()),
                f"{g.macro_f1.mean():.3f}",
            ]
        )
    append(
        md_table(
            [
                "Classes",
                "Year",
                "Rule",
                "Worst gate recall",
                "All local",
                "Benign local",
                "Attack recall",
                "Macro-F1",
            ],
            gates,
        )
    )
    pooled_cut = rt.query(
        "task=='original5' and policy=='aggregate' and representation=='ae' and seed==11"
    ).threshold.iloc[0]
    append(
        f"For seed 11 the late gate used {pooled_cut:.6f} under aggregate calibration and {info['late_threshold']:.6f} under subtype calibration. The early gate used {info['early_threshold']:.6f} under subtype calibration. The supplement gives each run’s cutoff for the original gate comparisons."
    )
    append(
        "The weakest subtype gains 3.26 and 1.12 percentage points of forwarding recall on the five-class 2017 and 2018 draws. More flows reach the cloud. For the seed-11 fit, 95% paired percentile intervals from 500 resamples of exact-vector groups were +1.10 to +6.35 points in 2017 and +0.13 to +0.42 points in 2018. One 2018 resample omitted a class and was excluded. The intervals describe one fitted model on each capture. The five-seed differences average different fitted models."
    )
    append(
        "On retraining without SlowHTTPTest, the gains fell to 0.14 points in 2017 and below 0.01 points in 2018. The corrected-release investigators report that the scheduled 2018 SlowHTTPTest activity failed to produce its intended behavior [4]. The historical 2018 balanced sample contained 45 distinct feature vectors among 10,990 occurrences of that label. The magnitude of the five-class routing benefit therefore depends materially on the labeling convention."
    )
    page("5  Where to place the gate")
    append(
        "The late gate encodes every flow and scores the ten-value vector. The early gate scores the 77 scaled features first, encodes only forwarded flows and uses the same latent RF at the cloud. A raw cascade uses exactly the early routing decision but forwards all 77 values to a raw RF. This holds routing fixed when comparing cloud representations. The early architecture was selected after observing CIC holdouts. Those comparisons are exploratory."
    )
    append("![Ordering of the gateway and cloud operations](routing_design.svg)")
    append(
        "Figure 2. Both paths start with the same 77 aligned, scaled features. Only flows meeting the cutoff continue on the horizontal path to the cloud RF."
    )
    caption("Table 7. End-to-end CIC results with matched pooled training")
    arch_rows = []
    for year in ["2017", "2018"]:
        base = rt.query("task=='original5' and policy=='per_subtype' and domain==@year")
        always = natural.query("model=='RF' and representation=='ae' and domain==@year")
        tree = natural.query("model=='Tree' and domain==@year")
        for mode, g, dim in [
            ("Always cloud", always, 77),
            ("Late gate", base.query("representation=='ae'"), 10),
            ("Early gate", early.query("domain==@year"), 10),
            ("Raw cascade", base.query("representation=='raw'"), 77),
            ("Local tree", tree, 0),
        ]:
            frac = g.escalation.mean() if "escalation" in g else float(dim > 0)
            arch_rows.append(
                [
                    year,
                    mode,
                    pct(frac),
                    avg(g.macro_f1),
                    pct(g.binary_recall.mean()),
                    pct(1 - g.recall_0.mean()),
                    f"{4 * dim * frac:.1f}",
                ]
            )
    append(
        md_table(
            ["Year", "System", "Forward", "Macro-F1", "Attack recall", "Benign FPR", "Bytes/flow"],
            arch_rows,
        )
    )
    append(
        "Bytes here count transmitted float32 feature values per incoming flow. The timing experiment includes request framing and replies. Early routing saved bandwidth and improved macro-F1 relative to late routing in both CIC environments. Keeping the gate and sending raw values increased classification quality again, especially on 2017. The local tree incurred zero traffic and had lower macro-F1 than the early gate in both years."
    )
    p = probe.query("task=='original5'").groupby("representation").domain_accuracy.mean()
    append(
        f"A linear probe predicted dataset year from balanced held-out records with mean accuracy {p.raw:.3f} from raw features, {p.pca:.3f} from PCA and {p.ae:.3f} from AE features. Chance was 0.500. Dataset information remained decodable after compression. The accompanying paired t-SNE panels color identical coordinates by year and class."
    )
    page("6  Frozen external evaluation")
    append(
        "USB-IDS-1 was collected at the University of Sannio [10]. We used its official 15% test file across all provided defense configurations. We recorded the external protocol before scoring, then applied the previously benchmarked CIC seed-11 scaler, models and cutoffs without target fitting. The raw comparator was reconstructed using the original CIC training records and verified against four stored CIC confusion matrices. The other fitted components were loaded from their existing artifacts."
    )
    total = sum(info["counts"].values())
    excluded = sum(n for k, n in info["counts"].items() if k.startswith("TCPFlood"))
    bad = sum(info["nonfinite"].values())
    overlap = sum(info["fit_overlap"].values())
    support = np.array(json.loads(eb.confusion)).sum(axis=1)
    assert total - excluded - bad == eb.n
    append(
        f"Of {total:,} release records, {excluded:,} carried the out-of-scope TCPFlood family and {bad:,} additional supported records had nonfinite features. The {int(eb.n):,} evaluated records included {support[0]:,} benign, {support[2]:,} Hulk, {support[3]:,} Slowhttptest and {support[4]:,} Slowloris records. GoldenEye was absent but remained a possible prediction. Its predictions count as errors for the true class. Tool names supply approximate cross-collection labels. Macro-F1 averages the four supported classes. Rows are weighted by occurrence within each class."
    )
    caption("Table 8. USB-IDS-1 official test file with fixed CIC models")
    append(
        md_table(
            ["System", "Forward", "Macro-F1", "Attack recall", "Benign FPR", "Bytes/flow"],
            [
                [
                    m,
                    pct(a.escalation),
                    f"{a.macro_f1:.4f}",
                    pct(a.binary_recall),
                    pct(a.benign_fpr),
                    f"{a.payload_bytes:.1f}",
                ]
                for m, a in usb_all.iterrows()
            ],
        )
    )
    caption("Table 9. Final per-class recall on the independent file")
    append(
        md_table(
            ["System", "Benign", "Hulk", "Slowhttptest", "Slowloris"],
            [
                [
                    m,
                    *[
                        pct(a["recall_" + k])
                        for k in ["BENIGN", "Hulk", "Slowhttptest", "Slowloris"]
                    ],
                ]
                for m, a in usb_all.iterrows()
            ],
        )
    )
    clean = usb.query("subset=='no_fit_overlap'").set_index("mode")
    append(
        f"The early gate changed forwarding by {100 * (eb.escalation - lb.escalation):+.2f} percentage points and macro-F1 by {eb.macro_f1 - lb.macro_f1:+.4f} relative to the late gate. Exact-vector screening found {overlap:,} USB records matching the CIC fitting or calibration draw. After screening, early and late macro-F1 remained {clean.loc['Early gate', 'macro_f1']:.4f} and {clean.loc['Late gate', 'macro_f1']:.4f}. The appendix gives exact confusion counts, including rare correct predictions rounded to 0.0% in Table 9."
    )
    page("6.1  Sensitivity to the training seed")
    append(
        "After observing the primary external result, we repeated the frozen specification with the other four original CIC training seeds. Each fit used the same CIC data partition, per-class training budget, source-only fitting rules and calibration procedure. For each additional seed, we first reconstructed the two natural CIC holdouts and verified 12 confusion matrices against the original score files. All five models per seed then scored the full supported USB cohort. This follow-up varies the trained model while holding the external collection fixed."
    )
    panel = pd.read_csv(ext / "external_seed_panel.csv").query("subset=='all'")
    assert len(panel) == 25 and panel.groupby("mode").seed.nunique().eq(5).all()
    caption("Table 9b. USB results across the five original CIC training seeds")
    append(
        md_table(
            [
                "System",
                "Macro-F1 ± SD",
                "F1 range",
                "Forward ± SD",
                "Benign FPR ± SD",
                "Attack recall ± SD",
            ],
            [
                [
                    mode,
                    avg(g.macro_f1),
                    f"{g.macro_f1.min():.3f}–{g.macro_f1.max():.3f}",
                    avg(g.escalation),
                    avg(g.benign_fpr),
                    avg(g.binary_recall),
                ]
                for mode, g in panel.groupby("mode", sort=False)
            ],
        )
    )
    caption("Table 9c. Paired changes when moving the gate before compression")
    changes = []
    for name, late_fits, early_fits in [
        *[
            (f"CIC {year}", late_cic.loc[late_cic.domain == year], early.loc[early.domain == year])
            for year in ["2017", "2018"]
        ],
        ("USB", panel.query("mode=='Late gate'"), panel.query("mode=='Early gate'")),
    ]:
        fields = ["escalation", "macro_f1"]
        delta = early_fits.set_index("seed")[fields] - late_fits.set_index("seed")[fields]
        assert len(delta) == 5 and not delta.isna().any().any()
        changes.append([name, avg(100 * delta.escalation), avg(delta.macro_f1)])
    append(
        md_table(
            ["Evaluation", "Forwarded change in percentage points", "Macro-F1 change"], changes
        )
    )
    append(
        "Each difference compares early and late routing on the same rows with the same seed. Negative forwarding differences mean less cloud traffic. The standard deviations reflect fitting variability conditional on the fixed capture. The primary seed-11 confusion counts remain the basis for the external per-class and model-size discussion."
    )
    panel_mean = panel.groupby("mode").macro_f1.mean()
    append(
        f"The compressed systems remained weak across all five seeds. Mean macro-F1 was {panel_mean['Early gate']:.3f} for early routing, {panel_mean['Raw cascade']:.3f} for the raw cascade and {panel_mean['Local tree']:.3f} for the local tree. The tree ranked first for the deployed seed, while the raw cascade had the higher five-seed mean. The simpler systems’ errors varied substantially with the training draw."
    )
    page("7  Communication and decision time")
    append(
        "Two processes exchanged request and response frames over localhost TCP on a Windows workstation with an AMD Ryzen 9 5900HS (eight cores, 16 logical processors). The benchmark used the same five-class seed-11 model as the external evaluation. One serial client consumed stored 2018 test features. Each configuration discarded eight warm-up batches, then timed 400 batch-one requests or 100 batches of 128. Timing covers client preprocessing, conditional routing, serialization, server inference and reply. Each live decision matched its frozen offline counterpart."
    )
    caption("Table 10. Warm latency per batch and application traffic per input flow")
    timing = []
    for v in bench["rows"]:
        timing.append(
            [
                v["batch"],
                {
                    "always_cloud": "Always cloud",
                    "cascade": "Late gate",
                    "gate_before_encoder": "Early gate",
                    "local_tree": "Local tree",
                }[v["mode"]],
                *[f"{v[k]:.2f}" for k in ["median_batch_ms", "p95_batch_ms", "p99_batch_ms"]],
                f"{v['flows_per_second']:,.0f}",
                f"{v['application_bytes_per_flow']:.2f}",
            ]
        )
    append(
        md_table(["Batch", "System", "p50 ms", "p95 ms", "p99 ms", "Flows/s", "Bytes/flow"], timing)
    )
    append(
        f"The serialized late edge bundle occupies {bench['edge_bundle_bytes']:,} bytes, the early bundle {bench['hybrid_bundle_bytes']:,} bytes, and the cloud RF {bench['cloud_classifier_bytes']:,} bytes. Both edge sizes include the scaler, encoder, logistic model, cutoff and schema. File size measures storage. Process memory, flow acquisition, power, WAN headers and WAN delay were outside the experiment. Batch-one latency has a long tail because remote decisions take the longer path. At batch 128, early routing reduced application traffic but had a higher p99 than always-cloud inference."
    )
    append(
        "As external systems context, Kuo and Wu measured 26.66 microseconds per flow averaged over a large inference workload on a Cortex-A53 Raspberry Pi 3 [7, Table 16]. Their hardware, input workload and timing boundary differ from our serial request-response path. A direct speed ratio would combine incompatible measurements."
    )
    page("8  Interpretation and availability")
    append(
        f"The external failure persists when the gate is bypassed. The always-cloud AE forest scored {usb_all.loc['Always cloud', 'macro_f1']:.4f} on USB. Keeping the early routing decisions and changing the cloud input to raw features raised macro-F1 to {usb_all.loc['Raw cascade', 'macro_f1']:.3f}. The local tree reached {usb_all.loc['Local tree', 'macro_f1']:.3f} while falsely flagging {pct(usb_all.loc['Local tree', 'benign_fpr'])} of benign flows. The raw cascade falsely flagged {pct(usb_all.loc['Raw cascade', 'benign_fpr'])}. A post hoc input-range check found that {pct(info['rows_outside_fit_range'] / eb.n)} of eligible USB records exceeded a CIC training minimum or maximum in at least one feature. This documents a difference in input support. It does not isolate its cause."
    )
    append(
        "The corrected CIC releases reprocess the original acquisitions. The independent USB acquisition tests the combined effects of a different network, extractor, class mixture and traffic generation process. It cannot identify which factor caused a score change. The primary USB evaluation used the existing deployment seed. The five-seed follow-up measures variation across fits on this same external collection. Neither design estimates population-wide performance across networks. Distinct feature vectors can still come from related sessions, even with exact-vector grouping."
    )
    append(
        "The five-class and four-class experiments address different label questions. Matching feature names does not establish identical extractor semantics. All models assign a known label, so these experiments measure closed-set classification. The occurrence ratios reflect the selected releases. The measured implementation starts with a completed flow. Live gateway detection latency, physical-device throughput, energy, and mitigation effectiveness require other measurements."
    )
    append("## Conclusion")
    append(
        "Routing before compression cut forwarding substantially on the two represented CIC environments. On USB nearly every flow was forwarded, and the compressed classifier misclassified almost every Hulk flow. The raw cascade and the local tree remained substantially more accurate, with different false-alarm costs. For this pipeline, a low communication cost on an in-domain benchmark gives little evidence that the same routing or recognition behavior will survive a change of acquisition."
    )
    append("## Code and data availability")
    append(
        "The accompanying package includes the Python implementation and pinned environment, model bundles for the frozen prototype, original and corrected split manifests, raw-derived score tables, bootstrap replicates and input checksums. The reproduction guide provides commands for verifying results, rescoring USB and retraining from the source datasets. Public data are available from the CIC publishers [8, 9], the DistriNet correction project [4] and the University of Sannio [10]. Source data are distributed by their maintainers."
    )
    page("References")
    refs = [
        "[1] B. H. Alrashid, M. Alwadi and Q. Abu Al-Haija. Hybrid-Pipeline-Based Detection and Classification of HTTP Slow Denial-of-Service Attacks Using Radial Basis Function Neural Networks. Journal of Cybersecurity and Privacy 6, article 64 (2026). https://doi.org/10.3390/jcp6020064",
        "[2] M. Cantone, C. Marrocco and A. Bria. Machine Learning in Network Intrusion Detection: A Cross-Dataset Generalization Study. IEEE Access (2024). https://doi.org/10.1109/ACCESS.2024.3472907",
        "[3] G. Engelen, V. Rimmer and W. Joosen. Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study. IEEE Security and Privacy Workshops, pp. 7–12 (2021). https://doi.org/10.1109/SPW53761.2021.00009",
        "[4] L. Liu, G. Engelen, T. Lynar, D. Essam and W. Joosen. Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE CNS, pp. 254–262 (2022). https://intrusion-detection.distrinet-research.be/CNS2022/",
        "[5] S. Teerapittayanon, B. McDanel and H. T. Kung. Distributed Deep Neural Networks over the Cloud, the Edge and End Devices. IEEE ICDCS (2017). https://arxiv.org/abs/1709.01921",
        "[6] X. Tong, Y. Feng and J. J. Li. Neyman-Pearson classification algorithms and NP receiver operating characteristics. Science Advances (2018). https://doi.org/10.1126/sciadv.aao1659",
        "[7] C. W. Kuo and C. X. Wu. A Lightweight Two-Stage Intrusion Detection Framework Optimized for Edge-Based IoT Environments. Computers, Materials & Continua (2026). https://doi.org/10.32604/cmc.2026.076767",
        "[8] Canadian Institute for Cybersecurity. Intrusion Detection Evaluation Dataset (CIC-IDS2017). University of New Brunswick. https://www.unb.ca/cic/datasets/ids-2017.html",
        "[9] Communications Security Establishment and Canadian Institute for Cybersecurity. CSE-CIC-IDS2018 on AWS. University of New Brunswick. https://www.unb.ca/cic/datasets/ids-2018.html",
        "[10] M. Catillo, A. Del Vecchio, L. Ocone, A. Pecchia and U. Villano. USB-IDS-1: a Public Multilayer Dataset of Labeled Network Flows for IDS Evaluation. IEEE/IFIP DSN Workshops (2021). https://idsdata.ding.unisannio.it/usbids1.html",
    ]
    paper.extend(refs)
    (dest / "Manuscript.md").write_text("\n\n".join(paper) + "\n", encoding="utf-8")
    appendix = [
        "# Numerical appendix",
        BYLINE,
        "All CIC transfer values below are means across five fitted models on the balanced target holdout. Counts in USB rows describe one frozen model on the official external test file.",
        "## Per-class AE transfer recall",
        md_table(
            ["Train", "Test", "Model", *labels],
            [
                [t, d, m, *[pct(g[f"recall_{i}"].mean()) for i in range(5)]]
                for (t, d, m), g in cross.groupby(["train", "domain", "model"])
            ],
        ),
        "## Matched pooled CIC calibration",
        "Means on natural-prevalence holdouts. The threshold table in the manuscript gives the seed-11 values used in the physical communication path on localhost.",
        md_table(
            [
                "Classes",
                "Year",
                "Rule",
                "Worst gate recall",
                "All local",
                "Benign local",
                "Attack recall",
                "Macro-F1",
            ],
            gates,
        ),
        "<!-- page -->",
        "## Independent confusion matrices",
        "Actual labels are rows and predicted labels are columns. GoldenEye can be predicted even though it has zero true support in this release.",
    ]
    for i, (mode, row) in enumerate(usb_all.iterrows()):
        if i == 3:
            appendix.extend(["<!-- page -->", "## Independent comparator errors"])
        appendix.extend(
            [
                "### " + mode,
                md_table(
                    ["True label", *labels],
                    [[k, *counts] for k, counts in zip(labels, json.loads(row.confusion))],
                ),
            ]
        )
    appendix.extend(
        [
            "### Published comparison points",
            md_table(
                ["Published study", "Reported measurement", "Comparison boundary"],
                [
                    [
                        "Cantone et al. [2]",
                        "SlowHTTPTest transfer MCC below 0.5",
                        "Binary transfer, different model and metric",
                    ],
                    [
                        "Kuo and Wu [7], Table 16",
                        "26.66 microseconds/flow on Cortex-A53",
                        "Large-batch inference on a physical device",
                    ],
                    [
                        "This study, Table 10",
                        "1.37 ms median early-gate decision",
                        "Warm batch one, two processes, Windows localhost",
                    ],
                ],
            ),
        ]
    )
    checks = pd.read_csv(ext / "external_range_counts.csv").nlargest(5, "outside_fit_range")
    appendix.extend(
        [
            "### Features outside the CIC fitting range",
            "The post hoc diagnostic counts eligible USB records below the fitted training minimum or above the fitted training maximum. A record may contribute to multiple features.",
            md_table(
                ["Feature", "USB records outside range", "Fraction"],
                [
                    [row.feature, f"{row.outside_fit_range:,}", pct(row.outside_fit_range / eb.n)]
                    for row in checks.itertuples()
                ],
            ),
        ]
    )
    appendix.extend(
        [
            "<!-- page -->",
            "## Additional diagnostics",
            "Year-colored and class-colored views show identical t-SNE coordinates from the frozen CIC bottleneck. Each year contributed 150 held-out points per class. The linear probe results are in the evidence folder.",
            "![Dataset and class views](domains.svg)",
            "Five-seed mean weakest-subtype forwarding recall and fraction resolved locally under the two calibration rules.",
            "![Calibration comparison](routing.svg)",
        ]
    )
    (dest / "Numerical_appendix.md").write_text("\n\n".join(appendix) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["run", "external", "destination"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.run, args.external, args.destination)
