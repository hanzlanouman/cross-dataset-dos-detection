# CICIDS2017 Hybrid Autoencoder + RBFNN Reproduction

## Current working setup (November 2026)

Use this `ddos_paper/` directory as the canonical project. The local `.venv/` contains Python 3.11
and the GPU-enabled dependencies; the system Python is not the project interpreter.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 doctor
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
powershell -ExecutionPolicy Bypass -File scripts\verify_base.ps1
```

For installation or repair: `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`.
The exact tested packages are in `requirements-lock.txt`. Fresh validation writes to
`artifacts/validation/` and checks that the historical results remain unchanged. See the updated
[runbook](docs/RUNBOOK.md) for full commands and the evaluation limitations to address in the next
extension. The sections below describe the existing research implementation and historical results.


This repository reproduces:

Alrashid, Alwadi, and Al-Haija, "Hybrid-Pipeline-Based Detection and Classification of HTTP Slow Denial-of-Service Attacks Using Radial Basis Function Neural Networks", Journal of Cybersecurity and Privacy, 2026.

The implementation uses the local CICIDS2017 CSV flow data under `data/`, with the primary source:

```text
data/CICIDS2017/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv
```

The reproduction keeps the paper's method as the target: clean CICIDS2017 DoS flow features, drop `Heartbleed`, balance five classes by random downsampling, min-max normalize, train an autoencoder, classify latent features with RBFNN, Random Forest, and LightGBM, then generate paper-style figures and tables.

## Setup

```powershell
conda env create -f environment.yml
conda activate slowdos-rbf-py311
slowdos-rbf doctor
```

If the environment already exists:

```powershell
conda env update -f environment.yml --prune
conda activate slowdos-rbf-py311
```

## Full Reproduction

```powershell
slowdos-rbf run-all --config configs/jcp_rbf.yaml
```

Main output:

```text
artifacts/runs/jcp-rbf-main/reports/reproduction_report.md
artifacts/runs/jcp-rbf-main/figures/
artifacts/runs/jcp-rbf-main/tables/
artifacts/runs/jcp-rbf-main/models/
```

## Step-by-Step Commands

```powershell
slowdos-rbf prepare-data --config configs/jcp_rbf.yaml
slowdos-rbf train-autoencoder --config configs/jcp_rbf.yaml
slowdos-rbf train-classifiers --config configs/jcp_rbf.yaml
slowdos-rbf run-cross-validation --config configs/jcp_rbf.yaml
slowdos-rbf run-sensitivity --config configs/jcp_rbf.yaml
slowdos-rbf benchmark-runtime --config configs/jcp_rbf.yaml
slowdos-rbf build-report --config configs/jcp_rbf.yaml
```

Detailed runbook (both tracks): [docs/RUNBOOK.md](docs/RUNBOOK.md).
Full write-up with all results and figures: [docs/REPORT.md](docs/REPORT.md).

For a fast end-to-end validation:

```powershell
slowdos-rbf run-all --config configs/jcp_rbf.yaml --smoke
```

## Reproduction Boundary

The paper does not publish source code, random seeds, exact sampled row indices, or the exact RBFNN implementation. This project therefore targets method-faithful reproduction rather than metric chasing. The report explicitly records any known ambiguity, including the paper's 10-vs-15 latent-dimension inconsistency.

## Extension (Master's contribution)

Track 1 above (CICIDS2017) stays frozen as the reproduction. Track 2 adds — without touching it — a three-part contribution on the same HTTP slow-DoS threat model:

1. **Cross-dataset generalization (RQ2)** — CICIDS2017 ↔ CSE-CIC-IDS2018 on a harmonized 77-feature space. The training domain's scaler + autoencoder are frozen and applied to the target (never refit), yielding a 4-way × 3-model matrix. In-domain ≈ 0.99; **cross-domain macro-F1 falls to 0.40–0.72** (quantified distribution shift).
2. **Combined-domain robustness (RQ3)** — training on harmonized 2017 + 2018 data **raises worst-domain macro-F1 from ≈ 0.38–0.74 to ≈ 0.99**, in a leakage-free controlled ablation.
3. **Edge-layer cascade (RQ4)** — a tiny binary edge detector filters traffic at the gateway and escalates only suspected attacks to the heavy multiclass cloud model; the edge stage is ≈ 35–52× faster and ≈ 3,500× smaller while keeping ≥ 0.97 attack recall.

Produce everything with one command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\produce_results.ps1
```

Or the individual stages — see [docs/RUNBOOK.md](docs/RUNBOOK.md) §3. Full write-up with all results and figures: [docs/REPORT.md](docs/REPORT.md); score-by-score baseline-vs-extension comparison: [docs/COMPARISON.md](docs/COMPARISON.md); verified 2018 harmonization map: [docs/cicids2018_schema.md](docs/cicids2018_schema.md).

> **Environment note:** numerics run on an **OpenBLAS** backend. The env originally shipped a broken Intel MKL runtime (`mkl_rt.3.dll` → `OSError 0xc06d007f`); switching BLAS to OpenBLAS resolves it (see RUNBOOK §0). Track 1 arrays remain byte-identical to the original run.
