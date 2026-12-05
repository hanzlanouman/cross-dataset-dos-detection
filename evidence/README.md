# Research evidence

**Author** — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad

**Co-Author** — Hanzla Nouman

The CSV and JSON files are selected snapshots of the completed research runs. SHA256.json records their exact bytes. Run `python scripts/supervisor_verify.py --evidence evidence` from the repository root to verify them without downloading data.

| Manuscript item | Evidence |
| --- | --- |
| Table 1, original-paper comparison | [Historical classifier metrics](historical/classifier_metrics.json) |
| Table 2, cohort composition | [Input files and hashes](cic/data.json), [group counts](cic/summaries/group_counts.csv), [schema](cic/schema.json) |
| Tables 3–5, directional transfer and corrected labels | [1,600 classifier evaluations](cic/classification.csv), [60 corrected-release evaluations](cic/corrected_results.csv) |
| Tables 6–7, calibration and routing | [960 routing evaluations](cic/routing.csv), [20 early-gate evaluations](cic/exploratory.csv), [paired bootstrap](cic/group_bootstrap.csv) |
| Tables 8–9c, USB results and paired changes | [10 primary evaluations](usb/external_scores.csv), [50 seed-panel evaluations](usb/external_seed_panel.csv), [input and model digests](usb/external_provenance.json), [range counts](usb/external_range_counts.csv) |
| Table 10, localhost cost | [Batch sizes, latency percentiles, throughput, application bytes and serialized sizes](cic/benchmark.json) |

Confusion matrices store true labels in rows and predictions in columns. The order is benign, GoldenEye, Hulk, SlowHTTPTest and Slowloris. USB macro-F1 averages the four supported true classes and retains errors predicted as GoldenEye. The USB `all` and `no_fit_overlap` rows are two views of the same acquisition. The five-seed panel includes the primary seed.

The [original CIC provenance](cic/provenance.json) records hashes and source paths as they existed when the experiments ran. It includes the split-manifest digests. The training workflow regenerates the row-level manifests, feature arrays and learned weights locally. [Reproduction instructions](../experiments/README.md)
