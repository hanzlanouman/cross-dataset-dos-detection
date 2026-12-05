# Historical reproduction

The historical implementation reproduced five-class flow classification on the CICIDS2017 Wednesday release, harmonized the 2018 schema, and evaluated cross-year transfer, pooling and an offline cascade. The [historical comparisons](COMPARISON.md) give the numerical results. The [revised manuscript](../paper/Manuscript.md) covers the later group-separated experiment and independent USB evaluation.

## Evaluation protocol

- **Preprocessing.** The original single-year configurations fit min-max scaling on the full cleaned dataset. An overlap audit found an exact training-vector match for 388 of 5,499 test occurrences in 2017 and 3,075 of 10,990 in 2018. The combined configuration uses training-only scaling. [Overlap evidence](../evidence/historical/REVIEW_EVIDENCE.json)
- **Cross-validation.** The classifiers use five folds of features from one previously fitted encoder. The reported variation applies to the classifier conditional on that representation. [Fold scores](../evidence/historical/cross_validation_results.csv)
- **RBFNN sensitivity.** The local implementation fits one bank of RBF centers. It records the paper's second center count as metadata. The last sensitivity configuration also changes regularization. [Sensitivity results](../evidence/historical/rbfnn_sensitivity.csv)
- **Pooling.** The classifier arms share a scaler and encoder trained on both years. The pooled arm sees additional classifier training examples. [Per-domain scores](../evidence/historical/combined_domain_results.csv)
- **Edge cost.** The historical first-stage latency compares individual stages, and the 907-byte file measures the logistic classifier alone. The 2018 operating point reached 0.9684 edge attack recall, selected on evaluated test labels. The revised study uses a disjoint calibration split and measures the complete localhost path and edge bundle. [Historical audit](../evidence/historical/REVIEW_EVIDENCE.json) · [Revised benchmark](../evidence/cic/benchmark.json)

The original extended report is preserved in Git commit `65bb635` at `docs/REPORT.md`. Reproduction commands and output locations are in the [runbook](RUNBOOK.md).
