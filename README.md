# Routing and compression for denial-of-service detection

**Author** — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad

**Co-Author** — Hanzla Nouman

[Citation metadata](CITATION.cff)

Research manuscript and reproducible experiments on CICIDS2017, CSE-CIC-IDS2018 and USB-IDS-1. The study asks when a gateway should decide which flows to forward and how much classification accuracy it retains when it sends ten autoencoder features instead of 77 flow statistics.

**Read the [manuscript](paper/Manuscript.pdf) or [numerical appendix](paper/Numerical_appendix.pdf).** Both are research drafts. The Markdown versions and figures are in [paper](paper/Manuscript.md).

## Findings

| Evaluation | Late gate | Early gate | Outcome |
| --- | ---: | ---: | --- |
| CICIDS2017, fraction forwarded | 94.8% | 43.9% | Macro-F1 rose from 0.767 to 0.830 |
| CSE-CIC-IDS2018, fraction forwarded | 81.6% | 32.2% | Macro-F1 rose from 0.937 to 0.975 |
| USB-IDS-1, mean macro-F1 | 0.008 | 0.008 | The raw-feature cascade averaged 0.519 and the local tree 0.415 |

CIC results average five fits on holdouts from two represented environments. The gate-placement comparison was exploratory. The USB evaluation used a separate collection with 542,923 eligible flows. Its five-seed follow-up measures fitting variability on that same collection. The deployment experiment measures a workstation client and server on localhost with completed flow records. [CIC routing scores](evidence/cic/routing.csv) · [Early-gate scores](evidence/cic/exploratory.csv) · [USB seed panel](evidence/usb/external_seed_panel.csv)

## Verify a clone

From the repository root, use Python 3.11. This check requires only the standard library. On Windows, `py -3.11` can replace `python`.

```sh
python scripts/supervisor_verify.py --evidence evidence
```

The verifier checks the evidence files against their SHA-256 manifest and reconstructs accuracy, macro-F1 and binary recall for 2,700 evaluations from the recorded confusion matrices. [Evidence guide](evidence/README.md)

## Repository guide

| Directory | Contents |
| --- | --- |
| [paper](paper/Manuscript.md) | Manuscript, appendix, PDFs and their figures |
| [experiments](experiments/README.md) | Protocols, datasets, stage order and commands for reproducing the results |
| [evidence](evidence/README.md) | Versioned aggregate results, input digests, schema and benchmark measurements |
| [src/slowdos_rbf](src/slowdos_rbf) and [configs](configs) | Shared model and preprocessing code and historical reproduction configurations |
| [scripts](scripts) and [tests](tests) | Windows/Python 3.11 entry points, study implementations and regression tests |
| [docs](docs/RUNBOOK.md) | Historical pipeline operations, feature harmonization and baseline comparisons |

Training reads publisher data from `data/` and generates arrays, fitted models, local reports and logs under `artifacts/`. Git tracks the selected research evidence under `evidence/`. See the [experiment guide](experiments/README.md) for input acquisition, model fitting and regenerating the manuscript tables.
