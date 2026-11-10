# HTTP Slow-DoS Detection — Reproduction, Cross-Dataset Generalization, Robustness & Edge Deployment

**Project:** Master's reproduce-and-extend study · **Code:** `slowdos_rbf` · **Runbook:** [RUNBOOK.md](RUNBOOK.md) · **Score-by-score comparison:** [COMPARISON.md](COMPARISON.md)

This is the full technical report. **Part A** documents the baseline paper in detail (background,
methodology, and every reported score). **Part B** documents our method-faithful reproduction with
identical figures/tables. **Part C** documents the extension — motivation, methodology, and results
for cross-dataset generalization (RQ2), combined-domain robustness (RQ3), and the edge-layer cascade
(RQ4). Every number is produced by this repository; every figure links to the generated SVG.

> **Baseline paper.** Alrashid, Alwadi, Abu Al-Haija, *Hybrid-Pipeline-Based Detection and
> Classification of HTTP Slow Denial-of-Service Attacks Using Radial Basis Function Neural Networks*,
> **J. Cybersecur. Priv. 2026, 6, 64** — <https://doi.org/10.3390/jcp6020064>.
> Local copy: [paper/jcp-06-00064-v3.pdf](paper/jcp-06-00064-v3.pdf).

---

## 0. Executive summary

| Axis | Baseline paper | This work |
|---|---|---|
| In-domain accuracy (CICIDS2017) | RF 99.43 %, LGBM 99.39 %, RBFNN 98.27 % | **reproduced** RF 99.27 %, LGBM 99.22 %, RBFNN 98.89 % |
| Datasets | CICIDS2017 only | **+ CSE-CIC-IDS2018** (harmonized 77-feature space) |
| Cross-dataset robustness | *named as future work, not done* | **measured**: cross-domain macro-F1 collapses to 0.40–0.72 |
| Robustness improvement | — | **combined-domain training: worst-domain macro-F1 0.38–0.74 → ≈ 0.99** |
| Deployment | latency/memory table only | **edge→cloud cascade**: edge stage ~35–52× faster, ~3,500× smaller, ≥ 0.97 attack recall |
| Leakage control | scaler fit on full data | **`train_only` no-leakage scaler** + frozen cross-domain scaler |

The extension directly delivers the paper's own stated future work: *"validate on additional
datasets … test robustness under distribution shift … calibrated decision thresholds to control
false positives."*

---

# Part A — The Baseline Paper (full detail)

## A.1 Problem & background

HTTP **slow** (low-rate) DoS attacks exhaust a web server's connection/resource pool using *valid*
but deliberately slow sessions, generating little traffic and closely resembling benign behavior.
Because they "operate under the radar," signature- and threshold-based defenses are largely
ineffective. The paper targets three HTTP slow-DoS families:

- **Slowloris** — many partial HTTP requests held open with trickled headers.
- **Slow POST (R-U-Dead-Yet style)** — large `Content-Length`, body sent extremely slowly.
- **Slow Read** — legitimate request, response read very slowly (zero-window).

The dataset realizes these via the tools **Slowloris, SlowHTTPTest, HULK, GoldenEye**. The paper's
related-work survey groups prior detectors into ML-based, DL-based (LSTM/CNN-LSTM/MLP — accurate but
heavy), hybrid/ensemble, and threshold/heuristic methods, and identifies the gap as a **lightweight,
automated-feature, deployable** detector — motivating an autoencoder (unsupervised feature
compression) feeding lightweight classifiers.

## A.2 Method (paper)

```
CICIDS2017 Wednesday flows
  └─ clean (drop null/invalid)  →  label-encode  →  min-max normalize  →  balance (downsample)
  └─ Autoencoder  77 → … → 10 latent → … → 77   (3 enc + 3 dec layers, MSE, Adam lr 1e-3,
                                                  50 epochs, batch 64, early-stop patience 10)
  └─ 10-dim latent → { RBFNN | Random Forest | LightGBM }
```

**Preprocessing choices (paper).** Records with null/invalid critical flow fields dropped (no
imputation — would distort protocol behavior); **simple random downsampling per class** (no SMOTE —
synthetic flows distort timing/protocol structure); `Heartbleed` excluded (only 11 rows); LabelEncoder;
min-max to [0,1]; stratified 80/20 split. Balanced to the minority count → **5,499 samples per class**.

**Hyperparameter optimization (paper).** Grid search + 5-fold CV, dual accuracy+F1 criterion:
- **RBFNN:** 2000 centers/layer, σ = 1.5, λ = 1e-8.
- **RF:** `n_estimators∈{100,200,300}`, `max_depth∈{10,20,30}`, `min_samples_split∈{2,4,6}` → best **100 estimators**.
- **LightGBM:** `num_leaves∈{31,63,127}`, `lr∈{0.01,0.05,0.1}`, `reg_α,reg_λ∈{0,0.1,0.5}` → best **63 leaves, lr 0.05, 0.1/0.1**.

**Metrics.** Accuracy, precision, specificity, recall, F1; plus training time, inference latency
(s/1000), and peak memory. Note the paper does **not** use reconstruction error in the decision rule
(auxiliary OOD experiment only).

## A.3 Paper's reported results

**Table A-1 — per-class & overall accuracy (paper Table 2; supports 1076–1097/class).**

| Model | Per-class P/R/F1 range | Overall accuracy |
|---|---|---:|
| AE + RBFNN | 0.97–1.00 (Class 1 recall = 1.00) | **98.27 %** |
| AE + Random Forest | 0.99–1.00 | **99.39 %** (abstract: 99.43 %) |
| AE + LightGBM | 0.99–1.00 | **99.39 %** |

**Table A-2 — 5-fold CV (paper Table 3):** RBFNN mean **0.98**, RF **0.99**, LightGBM **0.99**
(folds all 0.97–1.00).

**Table A-3 — RBFNN sensitivity (paper Table 4):**

| (centers₁, centers₂, λ) | Train time | Accuracy | F1 |
|---|---:|---:|---:|
| 300, 10, 1e-4 | ~40 s | 95.84 % | 0.95 |
| 400, 100, 1e-4 | ~120 s | 96.73 % | 0.96 |
| 2000, 2000, 1e-8 | ~200 s | 98.27 % | 0.98 |

**Latent-dimension study (paper):** reconstruction MSE varies only ~0.0002 across latent {5,10,15,20};
RBFNN accuracy spans ~88–98 %, **peaking at 15** — the source of the paper's 10-vs-15 ambiguity (method
states 10, analysis discusses 15). t-SNE of the 15-d latent cleanly separates the five classes.

**Table A-4 — runtime/deployment (paper Table 6; Intel i7-12700, 16 GB):**

| Pipeline | Train (s) | End-to-end (s/1000) | Classifier-only (s/1000) | Peak mem (MB) | Model size (MB) |
|---|---:|---:|---:|---:|---:|
| Autoencoder | 280.3 ± 19.3 | — | — | — | 0.092 |
| AE + RF | 334.5 ± 5.2 | 1.487 ± 0.097 | 0.627 ± 0.011 | 1.068 | **78.589** |
| AE + LightGBM | 46.1 ± 0.7 | 0.980 ± 0.037 | 0.153 ± 0.002 | 0.683 | 7.207 |
| AE + RBFNN | 2.3 ± 0.4 | 0.808 ± 0.035 | 0.006 ± 0.002 | 1.283 | 2.121 |

**Comparison to prior CICIDS2017 IDS work (paper Table 7):** RF 94.3 %, DT-ensemble 95.2 %, CNN 96.1 %,
K-Means+SVM 98.7 %, RL 91.2 %, DT 89.5 %; **this study AE+RF/LGBM 99.39 %, AE+RBFNN 98.27 %**.

## A.4 Paper's own limitations & future work (the extension hook)

The paper states: *"the study relies on **one benchmark dataset** and one feature design, so
generalization … is not guaranteed"* and *"preprocessing and class balancing … may not reflect
real-world base rates."* Its future work: *"validate the pipeline on **additional datasets** … test
robustness under **distribution shift and time-based splits** … extend toward **calibrated decision
thresholds** to control false positives."* **Our extension (Part C) addresses each of these.**

---

# Part B — Our Reproduction (RQ1)

**Run:** `artifacts/runs/jcp-rbf-main/` · **Data:** `data/CICIDS2017/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv`
· Method-faithful (the paper publishes no code/seeds/row indices).

### B.1 Data preparation

| Class | Raw | Clean | Balanced |
|---|---:|---:|---:|
| BENIGN | 440,031 | 439,683 | 5,499 |
| DoS Hulk | 231,073 | 230,124 | 5,499 |
| DoS GoldenEye | 10,293 | 10,293 | 5,499 |
| DoS slowloris | 5,796 | 5,796 | 5,499 |
| DoS Slowhttptest | 5,499 | 5,499 | 5,499 |
| *Heartbleed (excluded)* | 11 | — | — |

→ **27,495 rows × 77 features**, 21,996 train / 5,499 test. Exactly matches the paper's 5,499/class target.

![Dataset distribution](../artifacts/runs/jcp-rbf-main/figures/dataset_distribution_before_after.svg)

### B.2 Autoencoder

77→64→32→**10**→32→64→77; 50 epochs, Adam lr 1e-3, MSE, early-stop patience 10. Best validation
MSE ≈ 0.00114 (CUDA, ~48 s).

![AE architecture](../artifacts/runs/jcp-rbf-main/figures/autoencoder_architecture.svg)
![AE loss](../artifacts/runs/jcp-rbf-main/figures/autoencoder_loss.svg)

### B.3 Classification — per-class detail

**Table B-1 — reproduced per-class precision / recall / F1 (test split, 1,100/class).**

| Model | Class | Precision | Recall | F1 | Specificity |
|---|---|---:|---:|---:|---:|
| **RBFNN** (acc 98.89 %) | BENIGN | 0.9854 | 0.9791 | 0.9822 | 0.9964 |
| | DoS GoldenEye | 0.9883 | 1.0000 | 0.9941 | 0.9970 |
| | DoS Hulk | 0.9900 | 0.9927 | 0.9914 | 0.9975 |
| | DoS Slowhttptest | 0.9891 | 0.9873 | 0.9882 | 0.9973 |
| | DoS slowloris | 0.9918 | 0.9855 | 0.9886 | 0.9980 |
| **RandomForest** (acc 99.27 %) | BENIGN | 0.9864 | 0.9891 | 0.9877 | 0.9966 |
| | DoS GoldenEye | 0.9964 | 0.9991 | 0.9977 | 0.9991 |
| | DoS Hulk | 0.9955 | 0.9955 | 0.9955 | 0.9989 |
| | DoS Slowhttptest | 0.9927 | 0.9882 | 0.9904 | 0.9982 |
| | DoS slowloris | 0.9927 | 0.9918 | 0.9923 | 0.9982 |
| **LightGBM** (acc 99.22 %) | BENIGN | 0.9881 | 0.9855 | 0.9868 | 0.9970 |
| | DoS GoldenEye | 0.9937 | 0.9991 | 0.9964 | 0.9984 |
| | DoS Hulk | 0.9955 | 0.9945 | 0.9950 | 0.9989 |
| | DoS Slowhttptest | 0.9918 | 0.9900 | 0.9909 | 0.9980 |
| | DoS slowloris | 0.9918 | 0.9918 | 0.9918 | 0.9980 |

![Per-class accuracy](../artifacts/runs/jcp-rbf-main/figures/per_class_accuracy.svg)

| RBFNN | Random Forest | LightGBM |
|---|---|---|
| ![RBFNN CM](../artifacts/runs/jcp-rbf-main/figures/RBFNN_confusion_matrix.svg) | ![RF CM](../artifacts/runs/jcp-rbf-main/figures/RandomForest_confusion_matrix.svg) | ![LGBM CM](../artifacts/runs/jcp-rbf-main/figures/LightGBM_confusion_matrix.svg) |

### B.4 Cross-validation (5-fold)

| Model | F1 | F2 | F3 | F4 | F5 | **Mean acc** |
|---|---:|---:|---:|---:|---:|---:|
| RBFNN | 0.9898 | 0.9918 | 0.9904 | 0.9902 | 0.9902 | **0.9905** |
| RandomForest | 0.9927 | 0.9944 | 0.9931 | 0.9936 | 0.9945 | **0.9937** |
| LightGBM | 0.9915 | 0.9962 | 0.9927 | 0.9936 | 0.9938 | **0.9936** |

![CV accuracy](../artifacts/runs/jcp-rbf-main/figures/cross_validation_accuracy.svg)

### B.5 RBFNN sensitivity & latent-dimension study

| (centers₁, centers₂, λ) | Train time | **Reproduced acc** | Paper acc |
|---|---:|---:|---:|
| 300, 10, 1e-4 | 0.53 s | 98.31 % | 95.84 % |
| 400, 100, 1e-4 | 0.71 s | 98.27 % | 96.73 % |
| 2000, 2000, 1e-8 | 3.89 s | 98.89 % | 98.27 % |

| Latent dim | Val MSE | RBFNN acc |
|---:|---:|---:|
| 5 | 0.000721 | 98.73 % |
| 10 | 0.000773 | 98.73 % |
| 15 | 0.000313 | 98.80 % |
| 20 | 0.000379 | 99.00 % |

![RBFNN sensitivity](../artifacts/runs/jcp-rbf-main/figures/rbfnn_sensitivity.svg)
![Latent-dim accuracy](../artifacts/runs/jcp-rbf-main/figures/latent_dimension_accuracy.svg)
![Latent-dim reconstruction](../artifacts/runs/jcp-rbf-main/figures/latent_dimension_reconstruction.svg)

The 10-dim bottleneck is confirmed as a defensible paper-aligned choice; like the paper, accuracy
edges up slightly toward 15–20 dims. t-SNE of the latent space shows clean class separation:

![Latent t-SNE](../artifacts/runs/jcp-rbf-main/figures/latent_tsne.svg)

### B.6 Runtime / deployment cost (our hardware, GPU encoder)

| Model | End-to-end (ms/1000) | Classifier-only (ms/1000) | Model size (MB) | RSS Δ (MB) |
|---|---:|---:|---:|---:|
| RBFNN | 35.4 | 29.8 | 0.32 | 2.04 |
| Random Forest | 43.3 | 42.0 | 4.63 | 0.43 |
| LightGBM | 13.5 | 12.8 | 6.07 | 0.00 |

(Absolute latencies differ from the paper's i7-12700 numbers because hardware/back-end differ; the
*relative* ordering — RBFNN smallest model, LightGBM fastest — matches.)

### B.7 Reproduction verdict

Every paper component reproduces: 5,499/class balance, 77 features, 77→10 AE, all three classifiers,
per-class P/R/F1, CV, sensitivity, latent-dim, t-SNE, runtime. Overall accuracies land within ±0.6 pp
(RF 99.27 vs 99.39; LGBM 99.22 vs 99.39; **RBFNN 98.89 vs 98.27**, slightly higher). Exact equality is
not claimed (no published code/seeds). Full machine report:
`artifacts/runs/jcp-rbf-main/reports/reproduction_report.md`.

---

# Part C — The Extension

## C.1 Motivation & methodology

The baseline establishes a strong **in-domain** detector but, by the authors' own admission, leaves
generalization, distribution-shift robustness, and calibrated deployment open. We address all three
while **staying on the same HTTP slow-DoS threat model** (an IoT pivot was rejected — no mainstream IoT
dataset contains true HTTP *slow*-DoS).

**Two-track design.** Track 1 (Part B) stays frozen on CICIDS2017. Track 2 adds **CSE-CIC-IDS2018**
(DoS days: GoldenEye, Slowloris, Hulk, SlowHTTPTest) — the same attack family, a different year and
network, and a different CICFlowMeter version.

**Harmonization.** Both datasets are mapped to the **same canonical 77-feature space** (every 2018
column renamed to its 2017 equivalent) and the same 5-class label space. The full verified label map,
77-feature rename map, and data-quality gotchas are in [cicids2018_schema.md](cicids2018_schema.md).
CSE-CIC-IDS2018 DoS days clean to **2,089,122 rows** → balanced **54,950** (10,990/class).

**Leakage control (improvement over the paper).** The baseline fits the MinMax scaler on the full
cleaned data before splitting. We add `data.scaler_fit: train_only` (fit on the train split only) for
all extension claims, and in cross-dataset evaluation the **training-domain scaler + autoencoder are
frozen and applied to the target — never refit** (no target leakage).

**Research questions.** RQ2: does the method transfer across datasets? RQ3: does combined-domain
training improve robustness? RQ4: can it be deployed as an edge→cloud cascade?

## C2. CSE-CIC-IDS2018 in-domain baseline

**Run:** `artifacts/runs/cicids2018-main/`. Same pipeline, 2018 config.

| Class | Clean rows |
|---|---:|
| BENIGN | 1,434,822 |
| DoS Hulk | 461,912 |
| DoS Slowhttptest | 139,890 |
| DoS GoldenEye | 41,508 |
| DoS slowloris | 10,990 |

In-domain results (test split, 2,198/class): **RBFNN macro-F1 0.9991, RF 0.9996, LightGBM 0.9996** —
i.e. the *method itself* reproduces on a second dataset (all per-class P/R/F1 ≥ 0.997).

| 2018 distribution | 2018 per-class | 2018 RF confusion |
|---|---|---|
| ![d](../artifacts/runs/cicids2018-main/figures/dataset_distribution_before_after.svg) | ![p](../artifacts/runs/cicids2018-main/figures/per_class_accuracy.svg) | ![rf](../artifacts/runs/cicids2018-main/figures/RandomForest_confusion_matrix.svg) |

## C3. RQ2 — Cross-dataset generalization

**Run:** `artifacts/runs/cross-eval/`. Train each single-domain pipeline; score the *other* domain
with the training domain's frozen scaler + AE (off-diagonal cells use the full target balanced set).

**Table C-1 — 4-way × 3-model matrix (macro-F1).**

| Train → Test | RBFNN | Random Forest | LightGBM |
|---|---:|---:|---:|
| 2017 → 2017 (in-domain) | 0.9891 | 0.9927 | 0.9922 |
| 2018 → 2018 (in-domain) | 0.9991 | 0.9996 | 0.9996 |
| **2017 → 2018** | **0.7250** | 0.4529 | 0.4820 |
| **2018 → 2017** | **0.4807** | 0.3987 | 0.4099 |

**Per-class recall reveals *where* the shift bites (RBFNN, off-diagonal):**

| Class | 2017→2018 recall | 2018→2017 recall |
|---|---:|---:|
| BENIGN | 0.892 | 0.873 |
| DoS GoldenEye | 0.760 | 0.516 |
| DoS Hulk | 0.944 | 0.365 |
| DoS Slowhttptest | 0.501 | **0.000** |
| DoS slowloris | 0.507 | 0.996 |

**Findings.** (1) Both methods are ≈ 0.99 in-domain but lose 0.27–0.59 macro-F1 across domains — a
genuine, quantified distribution shift (different network/year/CICFlowMeter version), not a bug.
(2) The shift is **class-asymmetric**: `DoS Slowhttptest` recall **collapses to 0.00** transferring
2018→2017, while `slowloris` survives (0.996) — different tools fingerprint differently across
extractors. (3) The **AE-latent RBFNN transfers markedly better** (0.72 forward) than the tree models
(~0.45): the compressed bottleneck discards domain-specific nuisance variation that trees exploit
in-domain but that doesn't carry over.

| 2017→2018 (RBFNN) | 2018→2017 (RBFNN) | 2017→2018 (RF) |
|---|---|---|
| ![a](../artifacts/runs/cross-eval/figures/cm_cicids2017_to_cicids2018_RBFNN.svg) | ![b](../artifacts/runs/cross-eval/figures/cm_cicids2018_to_cicids2017_RBFNN.svg) | ![c](../artifacts/runs/cross-eval/figures/cm_cicids2017_to_cicids2018_RandomForest.svg) |

## C4. RQ3 — Combined-domain robustness (headline improvement)

**Run:** `artifacts/runs/cicids2017-2018-combined/`. A **controlled ablation**: one shared AE + scaler
trained on the combined 2017+2018 data (`balance_mode: per_domain` → 54,990 rows, 27,495/domain;
`scaler_fit: train_only`); only the **classifier's training-set composition** varies. Every setup is
scored on the *same* held-out test split, sliced per domain — so any gain is attributable to training
composition, not preprocessing.

**Table C-2 — per-domain macro-F1 and worst-domain macro-F1.**

| Model | Training set | macro-F1 @2017 | macro-F1 @2018 | **Worst-domain** |
|---|---|---:|---:|---:|
| RBFNN | 2017-only | 0.988 | 0.741 | 0.741 |
| RBFNN | 2018-only | 0.518 | 1.000 | 0.518 |
| RBFNN | **combined** | 0.986 | 0.998 | **0.986** |
| RandomForest | 2017-only | 0.994 | 0.381 | 0.381 |
| RandomForest | 2018-only | 0.394 | 0.999 | 0.394 |
| RandomForest | **combined** | 0.992 | 0.999 | **0.992** |
| LightGBM | 2017-only | 0.993 | 0.376 | 0.376 |
| LightGBM | 2018-only | 0.411 | 1.000 | 0.411 |
| LightGBM | **combined** | 0.992 | 1.000 | **0.992** |

**Finding.** Single-domain classifiers excel on their own domain and collapse on the other
(worst-domain 0.38–0.74). **Combined-domain training lifts worst-domain macro-F1 to ≈ 0.99 for every
model** while keeping each in-domain score near its single-domain best — it recovers near-in-domain
performance on *both* domains at once. This is leakage-free and isolates training composition as the
sole variable, making it the strongest, most defensible improvement. Tables:
`combined_domain_worst_case.csv`, `combined_domain_results.csv`; report:
`reports/combined_domain_report.md`.

## C5. RQ4 — Edge-layer cascade & deployability

**Architecture.** A tiny binary **edge** detector (logistic regression on the AE latent: benign vs.
any slow-DoS, tuned for high attack recall) runs at the gateway; only flows it flags escalate to the
heavy multiclass **cloud** model; unflagged flows are answered benign at the edge.

```
clients → edge gateway (binary, high-recall) ─ suspicious only → cloud (5-class RF/LGBM/RBFNN)
                       └ benign answered locally
```

**Table C-3 — cascade threshold sweep (CSE-CIC-IDS2018, RF cloud).**

| Threshold | Edge attack recall | Cascade macro-F1 | Escalation | Compute saved | Edge FPR |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.968 | 0.975 | 0.900 | 0.100 | 0.628 |
| 0.20 | 0.966 | 0.973 | 0.829 | 0.171 | 0.281 |
| 0.50 | 0.928 | 0.944 | 0.754 | 0.246 | 0.055 |
| 0.80 | 0.777 | 0.809 | 0.626 | 0.374 | 0.021 |
| 0.95 | 0.346 | 0.438 | 0.280 | 0.720 | 0.014 |

The threshold *is* the "calibrated decision threshold" the paper called for: it trades attack recall
against compute saved along a smooth curve.

**Table C-4 — chosen operating points (high-recall) per dataset.**

| Dataset | Edge attack recall | Cascade macro-F1 | Single-stage macro-F1 | Escalation | Edge size | Cloud size |
|---|---:|---:|---:|---:|---:|---:|
| CICIDS2017 | 0.992 | 0.987 | 0.993 | 0.87 | 0.0009 MB | 4.63 MB |
| CSE-CIC-IDS2018 | 0.968 | 0.975 | 0.9996 | 0.90 | 0.0009 MB | 3.06 MB |
| Combined | 0.987 | 0.986 | 0.996 | 0.90 | 0.0009 MB | 6.61 MB |

**Table C-5 — per-stage cost (CPU = gateway proxy, per 1000 flows).**

| Dataset | Stage | Model | Latency /1000 | Model size | RSS Δ |
|---|---|---|---:|---:|---:|
| 2017 | Edge | LogisticRegression | 1.25 ms | 0.0009 MB | 7.0 MB |
| 2017 | Cloud | RandomForest | 42.5 ms | 4.63 MB | 11.4 MB |
| 2018 | Edge | LogisticRegression | 1.26 ms | 0.0009 MB | 7.8 MB |
| 2018 | Cloud | RandomForest | 65.5 ms | 3.06 MB | 10.6 MB |

![Edge cascade threshold (2018)](../artifacts/runs/cicids2018-main/figures/edge_cascade_threshold.svg)

**Finding.** The edge stage is **~34–52× faster** and **~3,500× smaller** than the cloud model and
keeps cascade macro-F1 within ~1–2 pp of full single-stage inference at ≥ 0.97 attack recall — the
correct trade-off for a gateway, where misses are costly but false positives merely escalate.

---

## D. Discussion

- **In-domain accuracy hides fragility.** A 0.99-in-domain detector can shed ~0.5 macro-F1 on the same
  attacks in a different network/year. Reporting only in-domain numbers (as the baseline does)
  overstates readiness — exactly why the paper flagged this as future work.
- **Multi-domain training is a cheap, effective fix.** Because the 77-feature harmonization is clean,
  mixing domains restores worst-domain macro-F1 to ≈ 0.99 with no architectural change.
- **Compression aids transfer.** RBFNN on the AE latent generalizes far better cross-domain than tree
  models on the same latent — evidence the bottleneck filters domain-specific nuisance variation.
- **Deployability is quantified, not asserted.** The cascade reports escalation rate and compute saved
  plus latency/size — turning the paper's static cost table into an operating-point analysis.

## E. Limitations

- **Feature-extractor confound:** CICIDS2017 vs 2018 use different CICFlowMeter versions; part of the
  cross-domain gap is tooling, not behavior. The explicit 77-feature map (schema doc) documents every
  alignment.
- **Conservative compute-saved:** the balanced test set is 80 % attack, so the cascade legitimately
  escalates most flows (escalation 0.87–0.90, compute saved 0.10–0.13). In benign-dominated production
  traffic the same cascade skips the heavy stage for the benign majority → far higher real savings.
  The reported number is a floor.
- **Method-faithful, not bit-exact** reproduction; runs on an OpenBLAS backend (RUNBOOK §0); Track 1
  arrays are byte-identical to the original run.

## F. Conclusion & future work

The published CICIDS2017 HTTP slow-DoS detector reproduces well, but **single-domain models have
limited cross-dataset robustness**. Harmonized **multi-domain training restores worst-domain macro-F1
to ≈ 0.99**, and an **edge-layer cascade** makes the detector deployable at a gateway while retaining
high attack recall. The contribution is both empirical (cross-year generalization) and systems-oriented
(measured edge deployability), and it closes the exact gaps the original authors named.

Future work: time-based (chronological) splits within each dataset; a third dataset (e.g. a BCCC pair)
to remove the extractor confound; INT8 quantization of the encoder for microcontroller-class edges;
and reconstruction-error OOD triggering for zero-day slow-DoS variants.

## G. Reproducibility & artifact index

One command: `powershell -ExecutionPolicy Bypass -File scripts\produce_results.ps1` (see [RUNBOOK.md](RUNBOOK.md)).

| Result | Artifact |
|---|---|
| Reproduction (RQ1) | `artifacts/runs/jcp-rbf-main/` |
| 2018 in-domain | `artifacts/runs/cicids2018-main/` |
| Cross-dataset matrix (RQ2) | `artifacts/runs/cross-eval/cross_dataset_matrix.csv` (+ report, 12 CMs) |
| Combined robustness (RQ3) | `artifacts/runs/cicids2017-2018-combined/tables/combined_domain_worst_case.csv` |
| Edge cascade + cost (RQ4) | `<run>/tables/edge_cascade_metrics.csv`, `edge_vs_cloud_costs.csv` |
| Harmonization reference | [cicids2018_schema.md](cicids2018_schema.md) |
| Score-by-score comparison | [COMPARISON.md](COMPARISON.md) |
