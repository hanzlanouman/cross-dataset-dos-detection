# Runbook - baseline and extension development

Run these commands in the repository root. The supported interpreter is Python
3.11 in the local `.venv/`; use the scripts below instead of the system Python 3.13.

## Setup and daily checks

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 doctor
powershell -ExecutionPolicy Bypass -File scripts\test.ps1
```

`setup.ps1` finds Conda or uses an installed Python 3.11, creates `.venv/`, installs the exact
packages in `requirements-lock.txt`, installs the project in editable mode, and checks dependencies
and runtime health. It can be rerun. The lock targets Windows x64 / Python 3.11 / CUDA 12.4.
Conda users can alternatively create the named environment from `environment.yml`.

`run.ps1` selects the local interpreter, sets headless rendering and reasonable CPU thread limits,
and runs from the repository root even when called from another directory. Example:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 doctor
```

`doctor` imports all required libraries, checks actual dataset sources for each loader, runs
NumPy/KMeans numerics and a CUDA computation when a GPU is available, and exits nonzero on failure.
It does not write to the configured run directory. CUDA is optional: training also supports CPU.

## Verify the working base without replacing historical results

```powershell
powershell -ExecutionPolicy Bypass -File scripts\verify_base.ps1
# Quicker repeat: dependencies, tests, and compatibility of all nine saved classifiers:
powershell -ExecutionPolicy Bypass -File scripts\verify_base.ps1 -SkipPipeline
```

This command requires the three real CIC inputs and complete fitted historical runs in `artifacts/runs/`. A fresh clone can verify the [tracked evidence](../evidence/README.md) immediately. To generate fitted historical runs after acquiring the inputs, use the full regeneration procedure below.

The complete verification checks all three configurations, runs the tests, loads all nine saved
classifiers and their autoencoders, compares stored accuracies, then trains fresh smoke pipelines
for 2017, 2018, and combined data using the real CSVs. It also runs cross-dataset evaluation,
combined-domain evaluation, edge-cascade training, CPU/CUDA edge benchmarks, and SVG/report creation.
Outputs, logs, effective configs, and a JSON/Markdown validation report live under a new
`artifacts/validation/<timestamp>/` directory. It verifies that `artifacts/runs/` is unchanged.
Smoke scores are operational checks, not full research results.

## Existing research tracks

| Track | Config | Historical output |
|---|---|---|
| 2017 paper reproduction | `configs/jcp_rbf.yaml` | `artifacts/runs/jcp-rbf-main/` |
| 2018 in-domain | `configs/cicids2018_rbf.yaml` | `artifacts/runs/cicids2018-main/` |
| Combined domains | `configs/cicids2017_2018_combined.yaml` | `artifacts/runs/cicids2017-2018-combined/` |
| Cross-dataset matrix | both single-domain configs | `artifacts/runs/cross-eval/` |

[REPORT.md](REPORT.md) and [COMPARISON.md](COMPARISON.md) describe the historical research results.
The November setup preserves those files and results. Their scientific limitations are listed below. For the revised experiments, see the [research workflow](../experiments/README.md).

## Full regeneration

```powershell
powershell -ExecutionPolicy Bypass -File scripts\produce_results.ps1
# Isolated smoke validation instead:
powershell -ExecutionPolicy Bypass -File scripts\produce_results.ps1 -Smoke
```

Full regeneration writes to the configured main research run directories and may take hours because
of grid searches, CV, sensitivity experiments, and t-SNE. It checks each Python exit code and stops
immediately on failure. On a fresh checkout it trains missing baseline classifiers before extension
stages. For development use `verify_base.ps1`, or copy a config and give it a new `paths.run_dir`.

Individual commands:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 run-all --config configs/jcp_rbf.yaml --smoke
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 train-autoencoder --config configs/jcp_rbf.yaml --smoke
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 cross-evaluate --config-a configs/jcp_rbf.yaml --config-b configs/cicids2018_rbf.yaml --out artifacts/validation/manual-cross-eval
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 evaluate-combined --config configs/cicids2017_2018_combined.yaml
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 train-edge --config configs/jcp_rbf.yaml
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 benchmark-edge --config configs/jcp_rbf.yaml --devices cpu,cuda
```

All ordinary training/evaluation stages accept `--smoke` and `--no-figures`. Smoke stages use the
same `-smoke` run-directory suffix. Cross-evaluate and evaluate-combined consume existing trained
runs; use the effective configs generated by verification to evaluate smoke models.

## Starting a further extension

1. Copy the relevant configuration and select a new `paths.run_dir` for the experiment.
2. Set `data.scaler_fit: train_only` for new research; the historical single-domain configs retain
   `full_cleaned` scaling for reproduction compatibility.
3. Run diagnostics and tests through the local scripts, then smoke verification.
4. Keep new results and claims separate from the historical report until full evaluation completes.

Autoencoder training now seeds Python, NumPy, and PyTorch. Identical CPU runs are regression-tested;
bitwise parity between CPU/GPU or different hardware/library versions is not promised. The existing
frozen models are loaded unchanged. Model-persistence warnings caused by historical scikit-learn
versions are recorded by the compatibility check, which independently checks predictions.

Benchmarking uses `experiments.benchmark_n_jobs: 1` by default and records that classifier
thread budget in each cost row. This avoids repeated Windows prediction-pool creation and gives
edge/cloud comparisons a consistent CPU budget. Training still uses the configured parallelism.
Historical cost tables are preserved; fresh cost tables record the updated measurement protocol.

## Research boundaries carried forward

This setup makes the current implementation operational; it does not revise the published historical
experiments. Before making new scientific claims, address these protocol issues:

- The existing CV command evaluates classifiers on a fixed, previously trained encoder. It is not
  fold-independent validation of the full pipeline. Refit preprocessing and the encoder per fold
  for a full-pipeline CV claim.
- The existing edge operating threshold is selected on the test labels. Reserve separate calibration
  data and keep the final test set untouched for an unbiased deployment claim.
- 2017 and 2018 historical single-domain scalers use full cleaned data. The combined config uses
  training-only scaling. Keep those protocols explicit when comparing results.
- The cascade is an offline simulation on CSV flow features, not an installed live gateway.

## Troubleshooting

- The tested lock pins LightGBM 4.6.0. Version 4.7.0 reproduced a native access violation during
  the Windows classifier training chain on this host; the pinned version passes that chain.

- Use `scripts\setup.ps1` for missing dependencies; avoid modifying the global Python installation.
- `scripts\test.ps1` supplies a local pytest temp directory to avoid Windows system-temp ACL errors.
- For native-library failures, rerun setup and doctor; the tested pip NumPy/SciPy wheels use OpenBLAS.
  Do not apply the old MKL/scipy deletion instructions from earlier archive copies.
- All commands must use the same environment as their saved models; check `doctor` for the exact
  executable and versions. `requirements-lock.txt` records the tested package versions.
