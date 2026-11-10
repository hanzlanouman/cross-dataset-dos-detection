# Score-by-Score Comparison: Baseline Paper vs. This Work

A focused, 1-to-1 comparison of what the baseline paper reported, what we reproduced, and what the
extension **added and improved**. Full context and figures: [REPORT.md](REPORT.md). Commands:
[RUNBOOK.md](RUNBOOK.md).

Legend: **Baseline** = the paper's reported numbers · **Repro** = our reproduction on CICIDS2017 ·
**Ext** = our extension (CSE-CIC-IDS2018 / cross-dataset / combined / edge).

---

## 1. Reproduction fidelity — Paper vs. Repro (CICIDS2017)

### 1.1 Overall accuracy (1-to-1)

| Pipeline | Paper | Repro | Δ (pp) |
|---|---:|---:|---:|
| AE + RBFNN | 98.27 % | **98.89 %** | +0.62 |
| AE + Random Forest | 99.39 % (abs. 99.43 %) | **99.27 %** | −0.12 / −0.16 |
| AE + LightGBM | 99.39 % | **99.22 %** | −0.17 |

→ All within ±0.6 pp — a faithful reproduction. RBFNN slightly exceeds the paper (no published RBFNN
code/seed).

### 1.2 5-fold cross-validation (mean accuracy)

| Model | Paper | Repro |
|---|---:|---:|
| RBFNN | 0.98 | **0.9905** |
| Random Forest | 0.99 | **0.9937** |
| LightGBM | 0.99 | **0.9936** |

### 1.3 RBFNN sensitivity (accuracy)

| (centers₁, centers₂, λ) | Paper | Repro |
|---|---:|---:|
| 300, 10, 1e-4 | 95.84 % | 98.31 % |
| 400, 100, 1e-4 | 96.73 % | 98.27 % |
| 2000, 2000, 1e-8 | 98.27 % | 98.89 % |

(Our small-center configs are higher than the paper's — consistent with implementation differences in
the unpublished RBFNN; trend — more centers → higher accuracy — matches.)

### 1.4 Runtime / size (relative ordering matches; absolute differs by hardware)

| Model | Paper size | Repro size | Paper e2e (s/1000) | Repro e2e (s/1000) |
|---|---:|---:|---:|---:|
| AE + RBFNN | 2.12 MB | 0.32 MB | 0.808 | 0.035 |
| AE + Random Forest | 78.59 MB | 4.63 MB | 1.487 | 0.043 |
| AE + LightGBM | 7.21 MB | 6.07 MB | 0.980 | 0.014 |

(Paper: Intel i7-12700 CPU. Ours: GPU encoder + OpenBLAS — faster absolute latency; RBFNN remains
smallest, LightGBM fastest, RF largest in both.)

---

## 2. What the extension ADDS (not in the paper at all)

| Capability | Baseline | This work |
|---|---|---|
| Second dataset (CSE-CIC-IDS2018) | ✗ | ✓ in-domain RF/LGBM macro-F1 0.9996, RBFNN 0.9991 |
| Cross-dataset transfer measured | ✗ (named as future work) | ✓ 4-way × 3-model matrix |
| Robustness improvement | ✗ | ✓ combined-domain training |
| Edge→cloud cascade | ✗ (static cost table only) | ✓ calibrated cascade + cost |
| No-leakage scaler | ✗ (fit on full data) | ✓ `train_only` + frozen cross-domain scaler |

---

## 3. The problem the extension exposes — cross-dataset gap

In-domain both datasets are ≈ 0.99; **across** domains the same method collapses (macro-F1):

| Train → Test | RBFNN | Random Forest | LightGBM |
|---|---:|---:|---:|
| in-domain (avg of 2017→2017, 2018→2018) | 0.994 | 0.996 | 0.996 |
| **2017 → 2018** | 0.725 | 0.453 | 0.482 |
| **2018 → 2017** | 0.481 | 0.399 | 0.410 |
| **drop (in-domain − worst cross)** | **−0.51** | **−0.60** | **−0.59** |

Per-class, the collapse is asymmetric — e.g. `DoS Slowhttptest` recall **1.00 in-domain → 0.00**
transferring 2018→2017. This is the gap the paper's "generalization is not guaranteed" warned about,
now quantified.

---

## 4. The improvement — combined-domain robustness (before → after)

Worst-domain macro-F1 (the weakest of {2017, 2018} for each training setup):

| Model | Single-domain (2017-only) | Single-domain (2018-only) | **Combined** | **Improvement** |
|---|---:|---:|---:|---:|
| RBFNN | 0.741 | 0.518 | **0.986** | **+0.245 … +0.468** |
| Random Forest | 0.381 | 0.394 | **0.992** | **+0.598 … +0.611** |
| LightGBM | 0.376 | 0.411 | **0.992** | **+0.581 … +0.616** |

→ Combined training **recovers near-in-domain performance on both domains simultaneously**, turning the
≈ 0.4–0.7 worst-domain scores into ≈ 0.99. This is the headline improvement, and it is leakage-free.

---

## 5. The deployment improvement — edge→cloud cascade

| Metric (2018, RF cloud) | Single-stage (cloud only) | **Edge→cloud cascade** |
|---|---:|---:|
| Macro-F1 | 0.9996 | 0.975 (−0.02) |
| Edge attack recall | n/a | 0.968 |
| First-stage latency /1000 | 65.5 ms (full model) | **1.26 ms (edge)** → **~52× faster** |
| First-stage model size | 3.06 MB | **0.0009 MB** → **~3,500× smaller** |
| Flows reaching heavy model | 100 % | escalation-controlled (10–37 % saved across thresholds) |

→ A high-recall, near-zero-cost first stage filters traffic at the gateway; the heavy model only sees
escalated flows. The threshold provides the **calibrated decision control** the paper called for.

---

## 6. Plot-to-plot mapping (identical methodology, side by side)

Each baseline reproduction figure has an identically-generated counterpart on the new dataset(s), so
plots can be compared 1-to-1.

| Figure type | CICIDS2017 (repro) | CSE-CIC-IDS2018 | Combined | Cross-dataset |
|---|---|---|---|---|
| Class distribution (before/after) | `jcp-rbf-main/figures/dataset_distribution_before_after.svg` | `cicids2018-main/…` | `cicids2017-2018-combined/…` | — |
| AE architecture / loss | `…/autoencoder_architecture.svg`, `autoencoder_loss.svg` | ✓ | ✓ | — |
| Per-class accuracy | `…/per_class_accuracy.svg` | ✓ | ✓ | — |
| Confusion matrices (RBFNN/RF/LGBM) | `…/{RBFNN,RandomForest,LightGBM}_confusion_matrix.svg` | ✓ | ✓ | `cross-eval/figures/cm_*_to_*_*.svg` (12) |
| CV accuracy | `…/cross_validation_accuracy.svg` | ✓ | ✓ | — |
| RBFNN sensitivity | `…/rbfnn_sensitivity.svg` | ✓ | ✓ | — |
| Latent-dim accuracy / reconstruction | `…/latent_dimension_accuracy.svg`, `…_reconstruction.svg` | ✓ | ✓ | — |
| Latent t-SNE | `…/latent_tsne.svg` | ✓ | ✓ | — |
| Edge cascade threshold | `…/edge_cascade_threshold.svg` | ✓ | ✓ | — |

---

## 7. Bottom line

| Dimension | Result |
|---|---|
| **Accuracy** | Reproduced to within ±0.6 pp; method holds on a 2nd dataset (≈ 0.999 in-domain). |
| **Generalization** | Quantified a large cross-dataset drop (−0.5 to −0.6 macro-F1) the paper left open. |
| **Robustness (improvement)** | Combined training lifts worst-domain macro-F1 from 0.38–0.74 → ≈ 0.99. |
| **Latency / size (improvement)** | Edge stage ~34–52× faster, ~3,500× smaller, ≥ 0.97 attack recall. |
| **Method (improvement)** | Multi-domain harmonization, leakage-free `train_only` scaler, frozen cross-domain scaler, calibrated cascade threshold. |
