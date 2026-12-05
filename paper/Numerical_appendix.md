# Numerical appendix

Author — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad

Co-Author — Hanzla Nouman

All CIC transfer values below are means across five fitted models on the balanced target holdout. Counts in USB rows describe one frozen model on the official external test file.

## Per-class AE transfer recall

| Train | Test | Model | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2017 | 2018 | LightGBM | 90.0% | 33.8% | 24.0% | 11.9% | 43.3% |
| 2017 | 2018 | RBFNN | 75.4% | 20.4% | 94.3% | 11.9% | 55.0% |
| 2017 | 2018 | RF | 93.2% | 31.9% | 17.2% | 0.0% | 37.5% |
| 2018 | 2017 | LightGBM | 82.4% | 24.3% | 13.3% | 1.8% | 78.6% |
| 2018 | 2017 | RBFNN | 76.6% | 28.6% | 29.0% | 0.0% | 96.5% |
| 2018 | 2017 | RF | 86.7% | 25.2% | 10.8% | 1.3% | 91.4% |

## Matched pooled CIC calibration

Means on natural-prevalence holdouts. The threshold table in the manuscript gives the seed-11 values used in the physical communication path on localhost.

| Classes | Year | Rule | Worst gate recall | All local | Benign local | Attack recall | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Four | 2017 | Pooled | 98.0% | 8.3% | 11.5% | 97.2% | 0.771 |
| Four | 2017 | Subtype | 98.2% | 8.2% | 11.5% | 97.3% | 0.771 |
| Four | 2018 | Pooled | 99.6% | 12.7% | 17.3% | 99.3% | 0.914 |
| Four | 2018 | Subtype | 99.6% | 12.7% | 17.2% | 99.3% | 0.913 |
| Five | 2017 | Pooled | 94.0% | 9.3% | 13.4% | 97.4% | 0.764 |
| Five | 2017 | Subtype | 97.2% | 5.2% | 7.7% | 98.1% | 0.767 |
| Five | 2018 | Pooled | 98.0% | 18.8% | 26.3% | 99.0% | 0.936 |
| Five | 2018 | Subtype | 99.2% | 18.4% | 25.9% | 99.3% | 0.937 |

<!-- page -->

## Independent confusion matrices

Actual labels are rows and predicted labels are columns. GoldenEye can be predicted even though it has zero true support in this release.

### Always cloud

| True label | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- |
| Benign | 2125 | 19 | 1 | 43522 | 41 |
| GoldenEye | 0 | 0 | 0 | 0 | 0 |
| Hulk | 360886 | 13959 | 10 | 105328 | 11342 |
| SlowHTTPTest | 188 | 35 | 128 | 1006 | 2515 |
| Slowloris | 645 | 0 | 0 | 954 | 219 |

### Late gate

| True label | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- |
| Benign | 2126 | 19 | 1 | 43521 | 41 |
| GoldenEye | 0 | 0 | 0 | 0 | 0 |
| Hulk | 360896 | 13959 | 0 | 105328 | 11342 |
| SlowHTTPTest | 316 | 35 | 0 | 1006 | 2515 |
| Slowloris | 645 | 0 | 0 | 954 | 219 |

### Early gate

| True label | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- |
| Benign | 2277 | 0 | 0 | 43405 | 26 |
| GoldenEye | 0 | 0 | 0 | 0 | 0 |
| Hulk | 360886 | 13959 | 10 | 105328 | 11342 |
| SlowHTTPTest | 188 | 35 | 128 | 1006 | 2515 |
| Slowloris | 645 | 0 | 0 | 954 | 219 |

<!-- page -->

## Independent comparator errors

### Raw cascade

| True label | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- |
| Benign | 44521 | 941 | 236 | 10 | 0 |
| GoldenEye | 0 | 0 | 0 | 0 | 0 |
| Hulk | 114345 | 5776 | 371334 | 60 | 10 |
| SlowHTTPTest | 609 | 3 | 6 | 2518 | 736 |
| Slowloris | 1185 | 0 | 0 | 0 | 633 |

### Local tree

| True label | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- |
| Benign | 31387 | 10183 | 4138 | 0 | 0 |
| GoldenEye | 0 | 0 | 0 | 0 | 0 |
| Hulk | 745 | 14279 | 476490 | 1 | 10 |
| SlowHTTPTest | 73 | 430 | 175 | 2492 | 702 |
| Slowloris | 44 | 562 | 168 | 411 | 633 |

### Published comparison points

| Published study | Reported measurement | Comparison boundary |
| --- | --- | --- |
| Cantone et al. [2] | SlowHTTPTest transfer MCC below 0.5 | Binary transfer, different model and metric |
| Kuo and Wu [7], Table 16 | 26.66 microseconds/flow on Cortex-A53 | Large-batch inference on a physical device |
| This study, Table 10 | 1.37 ms median early-gate decision | Warm batch one, two processes, Windows localhost |

### Features outside the CIC fitting range

The post hoc diagnostic counts eligible USB records below the fitted training minimum or above the fitted training maximum. A record may contribute to multiple features.

| Feature | USB records outside range | Fraction |
| --- | --- | --- |
| SYN Flag Count | 540,398 | 99.5% |
| Subflow Fwd Packets | 539,160 | 99.3% |
| ACK Flag Count | 539,066 | 99.3% |
| PSH Flag Count | 538,328 | 99.2% |
| Bwd PSH Flags | 536,960 | 98.9% |

<!-- page -->

## Additional diagnostics

Year-colored and class-colored views show identical t-SNE coordinates from the frozen CIC bottleneck. Each year contributed 150 held-out points per class. The linear probe results are in the evidence folder.

![Dataset and class views](domains.svg)

Five-seed mean weakest-subtype forwarding recall and fraction resolved locally under the two calibration rules.

![Calibration comparison](routing.svg)
