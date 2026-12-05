# Historical paper and reproduction comparison

The original paper trained on balanced CICIDS2017 flows. The local reproduction used the same classification task and a narrower 77–64–32–10 encoder. The published encoder diagram shows 77–128–64–10. Table 7 of the paper gives 99.39% for the random forest and its abstract gives 99.43%. The table below uses the body consistently. [Published paper](https://doi.org/10.3390/jcp6020064) · [Local classifier scores](../evidence/historical/classifier_metrics.json)

| AE classifier | Paper accuracy | Local accuracy | Paper latency, seconds per 1,000 | Local latency, seconds per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| RBFNN | 98.27% | 98.89% | 0.808 | 0.0354 |
| Random forest | 99.39% | 99.27% | 1.487 | 0.0433 |
| LightGBM | 99.39% | 99.22% | 0.980 | 0.0135 |

RBFNN had the lowest end-to-end latency in the published study. LightGBM had the lowest local latency and the largest local classifier file. Absolute times depend on hardware and measurement conditions. The largest accuracy difference was 0.62 percentage points. [Local runtime measurements](../evidence/historical/runtime_costs.csv)

## Cross-year transfer

| Historical macro-F1 | RBFNN | Random forest | LightGBM |
| --- | ---: | ---: | ---: |
| 2017 → 2018 | 0.725 | 0.453 | 0.482 |
| 2018 → 2017 | 0.481 | 0.399 | 0.410 |

The diagonal uses each year's held-out split. The cross-year cells use the full balanced target-year sample and the source year's frozen preprocessing. In a later replay, ten cells matched on accuracy and macro-F1. Two RBFNN cells differed by less than 0.00019 macro-F1. [Archived matrix](../evidence/historical/cross_dataset_matrix.csv) · [Confusion counts](../evidence/historical/cross_dataset_results.json)

The historical combined experiment attained worst-domain macro-F1 of 0.986–0.992. All arms shared an encoder fitted on both years. Pooling also increased the number of classifier training rows. These scores describe represented environments. The revised study uses matched training budgets and reports an independent acquisition. [Combined-domain results](../evidence/historical/combined_domain_worst_case.csv) · [Revised manuscript](../paper/Manuscript.md)
