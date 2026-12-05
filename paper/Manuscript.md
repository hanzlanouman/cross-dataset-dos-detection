# Routing and compression for denial of service detection across three flow benchmarks

Author — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad

Co-Author — Hanzla Nouman

Unpublished research manuscript  |  19 November 2026

## Abstract

A gateway can classify a flow as benign or forward it for attack classification. We ask whether it should make that decision before or after compressing 77 flow statistics into ten values. We compared the two processing orders on CICIDS2017 and CSE-CIC-IDS2018, keeping identical feature vectors in a common partition. Across five fits trained on both environments, routing before compression reduced forwarding from 94.8% to 43.9% on the 2017 holdout and from 81.6% to 32.2% on the 2018 holdout. Macro-F1 rose from 0.767 to 0.830 and from 0.937 to 0.975, respectively. Calibrating the gate per attack subtype also improved the weakest subtype’s forwarding recall, although most of that gain disappeared after removing a disputed label. We froze the prototype and tested 542,923 supported records from the independent USB-IDS-1 release. Both compressed cascades forwarded over 99.8% of flows and scored about 0.013 macro-F1. A cascade sending raw features reached 0.617, and a local decision tree reached 0.730. The substantial CIC routing gains did not carry over to the independent acquisition.

## Research questions

RQ1 asks how accurately a model trained in one CIC environment predicts attack subtypes in the other. RQ2 asks what compression contributes at a fixed training budget. RQ3 asks how protecting the weakest subtype during calibration changes routing and final classification. RQ4 asks what moving that gate changes in classification quality, transmitted bytes and decision time, including how a frozen design behaves in an independent collection.

The contribution is an empirical comparison of routing and compression order, with a common cloud classifier, matched training budgets and a measured communication path. A negative transfer result matters operationally because a flow classified as benign at the gateway receives no subsequent review.

![Comparison of gate placement](gate_transfer.svg)

Figure 1. CIC bars average five fits evaluated in represented environments. USB bars evaluate the frozen seed-11 model on the independent acquisition.

<!-- page -->

## 1  Published baseline and experimental lineage

Alrashid, Alwadi and Abu Al-Haija studied HTTP denial-of-service recognition from CICIDS2017 flows [1]. Their autoencoder produced ten features for a random forest (RF), LightGBM or radial basis function neural network (RBFNN). Their accuracy estimates concern a within-year experiment. Our historical reproduction used the corresponding 2017 task. The revised study changes the split, training budget and model settings. Its scores answer different questions.

Figure 3 in the published paper shows a 77–128–64–10 encoder and mirrored decoder, with up to 50 epochs, batch size 64 and early stopping. The local reproduction used a narrower 77–64–32–10 encoder. It reproduced the task and three classifier families with different hidden widths. The revision retains the narrower encoder and fixes training at 20 epochs for all comparison arms.

### Table 1. Accuracy on the historical CICIDS2017 task

| AE classifier | Published [1], Table 7 | Local reproduction |
| --- | --- | --- |
| RBFNN | 98.27% | 98.89% |
| RF | 99.39% | 99.27% |
| LightGBM | 99.39% | 99.22% |

The published abstract gives 99.43% for RF. Table 1 uses the body’s Table 7 consistently. The local reproduction used 5,499 test occurrences and the historical preprocessing and tuning procedure. A later audit found 388 of those occurrences had exact 77-feature matches in training. On the historical 2018 split the equivalent figure was 3,075 of 10,990. Agreement with the published accuracy therefore motivates a more demanding evaluation.

Cantone, Marrocco and Bria observed poor cross-dataset transfer for CIC-based detectors, including SlowHTTPTest binary Matthews correlation coefficients below 0.5 in their cross-dataset comparison [2]. Engelen et al. and Liu et al. documented flow reconstruction and labeling errors [3, 4]. We evaluate both the original label task and a four-class corrected-release sensitivity analysis.

Distributed inference with local exits predates this study [5]. Tong et al. formalized classification under error constraints [6]. Kuo and Wu report two-stage edge intrusion detection timings on a Raspberry Pi [7]. Our comparison asks where a one-sided benign decision belongs relative to a ten-feature encoder, and measures the consequences with the same target records. The literature values use different labels or measurement boundaries and provide context for the within-study comparisons.

<!-- page -->

## 2  Cohorts and model fitting

The original cohort comprises 2,780,517 finite records from Wednesday of CICIDS2017 and February 15–16 of CSE-CIC-IDS2018 [8, 9]. The five classes are benign, GoldenEye, Hulk, SlowHTTPTest and Slowloris. We harmonized field names, removed a duplicated header-length column and retained 77 float32 measurements. Protocol is absent from the 2017 machine-learning CSV. Training and inference use completed flow records.

### Table 2. Capture-prevalence test support in the fixed five-class draws

| Year | Benign | GoldenEye | Hulk | SlowHTTPTest | Slowloris |
| --- | --- | --- | --- | --- | --- |
| 2017 | 13,198 | 302 | 6,148 | 174 | 178 |
| 2018 | 14,113 | 417 | 4,498 | 856 | 116 |

We normalized signed zero and assigned identical unscaled vectors across files to a common hash group. A deterministic hash partition assigns roughly 70% of groups to training, 15% to calibration and 15% to testing. The natural evaluation draws 20,000 occurrences per year from that test partition. The balanced evaluation draws 500 per class from the same partition. These views can overlap. A single-domain arm fits 1,000 rows per class. Matched pooling uses 500 per class per year and full pooling uses 1,000 per class per year. Calibration uses up to 20,000 rows per represented year. Target test labels enter only evaluation.

Each arm fits a MinMax scaler on its own training sample, with clipping disabled. Inputs are scaled raw features, ten full-SVD principal components (PCA), or ten latent features from a symmetric 77–64–32–10 autoencoder (AE) with mirrored decoder. The AE uses Adam, mean squared reconstruction error, learning rate 0.001, batch 128 and 20 epochs. The RF has 64 trees with depth capped at 16. LightGBM uses 60 rounds and 31 leaves. The Gaussian RBFNN has 128 centers, bandwidth 1.5 and ridge penalty 0.00001. The local decision tree has maximum depth eight.

Seeds 11, 23, 37, 53 and 71 vary training samples and fits on one fixed partition. Tables with ± report arithmetic mean and sample standard deviation across these five repeats. Macro-F1 equally weights the supported true classes. Attack recall counts any nonbenign prediction as detection. Subtype recall requires the correct class. Benign false-positive rate counts benign records assigned an attack label.

<!-- page -->

## 3  Directional transfer and representation

### Table 3. Balanced original-label macro-F1 for the AE classifiers

| Training → test | RF | LightGBM | RBFNN |
| --- | --- | --- | --- |
| 2017 → 2018 | 0.334 ± 0.033 | 0.388 ± 0.062 | 0.474 ± 0.105 |
| 2018 → 2017 | 0.353 ± 0.023 | 0.339 ± 0.027 | 0.387 ± 0.054 |

### Table 4. RF mean macro-F1 at fixed target support

| Training | Test | Raw 77 | PCA 10 | AE 10 |
| --- | --- | --- | --- | --- |
| 2017 | 2017 | 0.994 | 0.989 | 0.982 |
| 2017 | 2018 | 0.421 | 0.509 | 0.334 |
| 2018 | 2017 | 0.489 | 0.444 | 0.353 |
| 2018 | 2018 | 0.998 | 0.997 | 0.989 |
| Pool full | 2017 | 0.994 | 0.990 | 0.984 |
| Pool full | 2018 | 1.000 | 0.998 | 0.997 |
| Pool matched | 2017 | 0.992 | 0.984 | 0.970 |
| Pool matched | 2018 | 0.999 | 0.996 | 0.987 |

For the original labels, PCA had the highest RF macro-F1 from 2017 to 2018. Raw features led from 2018 to 2017 and on both matched-pool holdouts. The 2017-to-2018 AE RBFNN mean had substantial between-seed variability. Per-class transfer recalls for all three AE classifiers appear in the numerical appendix.

### Table 5. Corrected releases, four supported classes, balanced RF macro-F1

| Training → test | Raw 77 | AE 10 |
| --- | --- | --- |
| 2017 → 2018 | 0.381 ± 0.021 | 0.344 ± 0.015 |
| 2018 → 2017 | 0.785 ± 0.075 | 0.405 ± 0.116 |
| Pool matched → 2017 | 0.999 ± 0.000 | 0.967 ± 0.006 |
| Pool matched → 2018 | 0.999 ± 0.001 | 0.987 ± 0.004 |

We repeated the RF analysis on independently re-extracted and relabeled versions of the same three capture days [4]. We retained benign, GoldenEye, Hulk and Slowloris and excluded attempted categories. Up to 8,000 rows per class and year were sampled by random priority before finite filtering. A global 80/20 exact-vector group split supplied 1,000 training rows per class in each arm and 500 per class in each test year. Extraction, labels and cohort construction change together. The directional asymmetry persisted, with raw RF ahead of AE RF on each corrected transfer.

<!-- page -->

## 4  What the routing constraint protects

The edge uses a balanced logistic regression to score each flow. A score at or above the cutoff forwards the flow. Any lower score produces a final benign prediction. To target 99% empirical gate recall, sort calibration attack scores in ascending order and take the value at zero-based index floor(n/100). The aggregate rule uses all attacks. The subtype rule computes the cutoff for each attack class and takes the minimum, producing one frozen operational cutoff. Equality is forwarded. This constraint bounds calibration misses and makes no guarantee about a new capture.

### Table 6. Matched pooled AE gate on the capture-prevalence draws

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

For seed 11 the late gate used 0.084256 under aggregate calibration and 0.061203 under subtype calibration. The early gate used 0.222684 under subtype calibration. The supplement gives each run’s cutoff for the original gate comparisons.

The weakest subtype gains 3.26 and 1.12 percentage points of forwarding recall on the five-class 2017 and 2018 draws. More flows reach the cloud. For the seed-11 fit, 95% paired percentile intervals from 500 resamples of exact-vector groups were +1.10 to +6.35 points in 2017 and +0.13 to +0.42 points in 2018. One 2018 resample omitted a class and was excluded. The intervals describe one fitted model on each capture. The five-seed differences average different fitted models.

On retraining without SlowHTTPTest, the gains fell to 0.14 points in 2017 and below 0.01 points in 2018. The corrected-release investigators report that the scheduled 2018 SlowHTTPTest activity failed to produce its intended behavior [4]. The historical 2018 balanced sample contained 45 distinct feature vectors among 10,990 occurrences of that label. The magnitude of the five-class routing benefit therefore depends materially on the labeling convention.

<!-- page -->

## 5  Where to place the gate

The late gate encodes every flow and scores the ten-value vector. The early gate scores the 77 scaled features first, encodes only forwarded flows and uses the same latent RF at the cloud. A raw cascade uses exactly the early routing decision but forwards all 77 values to a raw RF. This holds routing fixed when comparing cloud representations. The early architecture was selected after observing CIC holdouts. Those comparisons are exploratory.

![Ordering of the gateway and cloud operations](routing_design.svg)

Figure 2. Both paths start with the same 77 aligned, scaled features. Only flows meeting the cutoff continue on the horizontal path to the cloud RF.

### Table 7. End-to-end CIC results with matched pooled training

| Year | System | Forward | Macro-F1 | Attack recall | Benign FPR | Bytes/flow |
| --- | --- | --- | --- | --- | --- | --- |
| 2017 | Always cloud | 100.0% | 0.768 ± 0.029 | 98.6% | 7.7% | 308.0 |
| 2017 | Late gate | 94.8% | 0.767 ± 0.029 | 98.1% | 7.6% | 37.9 |
| 2017 | Early gate | 43.9% | 0.830 ± 0.023 | 97.4% | 4.9% | 17.6 |
| 2017 | Raw cascade | 43.9% | 0.973 ± 0.003 | 98.0% | 0.7% | 135.3 |
| 2017 | Local tree | 0.0% | 0.759 ± 0.045 | 99.8% | 5.0% | 0.0 |
| 2018 | Always cloud | 100.0% | 0.936 ± 0.019 | 99.8% | 1.6% | 308.0 |
| 2018 | Late gate | 81.6% | 0.937 ± 0.018 | 99.3% | 1.5% | 32.6 |
| 2018 | Early gate | 32.2% | 0.975 ± 0.011 | 99.8% | 0.3% | 12.9 |
| 2018 | Raw cascade | 32.2% | 0.983 ± 0.030 | 100.0% | 0.2% | 99.2 |
| 2018 | Local tree | 0.0% | 0.848 ± 0.015 | 100.0% | 4.2% | 0.0 |

Bytes here count transmitted float32 feature values per incoming flow. The timing experiment includes request framing and replies. Early routing saved bandwidth and improved macro-F1 relative to late routing in both CIC environments. Keeping the gate and sending raw values increased classification quality again, especially on 2017. The local tree incurred zero traffic and had lower macro-F1 than the early gate in both years.

A linear probe predicted dataset year from balanced held-out records with mean accuracy 0.881 from raw features, 0.730 from PCA and 0.682 from AE features. Chance was 0.500. Dataset information remained decodable after compression. The accompanying paired t-SNE panels color identical coordinates by year and class.

<!-- page -->

## 6  Frozen external evaluation

USB-IDS-1 was collected at the University of Sannio [10]. We used its official 15% test file across all provided defense configurations. We recorded the external protocol before scoring, then applied the previously benchmarked CIC seed-11 scaler, models and cutoffs without target fitting. The raw comparator was reconstructed using the original CIC training records and verified against four stored CIC confusion matrices. The other fitted components were loaded from their existing artifacts.

Of 722,027 release records, 179,104 carried the out-of-scope TCPFlood family and 0 additional supported records had nonfinite features. The 542,923 evaluated records included 45,708 benign, 491,525 Hulk, 3,872 Slowhttptest and 1,818 Slowloris records. GoldenEye was absent but remained a possible prediction. Its predictions count as errors for the true class. Tool names supply approximate cross-collection labels. Macro-F1 averages the four supported classes. Rows are weighted by occurrence within each class.

### Table 8. USB-IDS-1 official test file with fixed CIC models

| System | Forward | Macro-F1 | Attack recall | Benign FPR | Bytes/flow |
| --- | --- | --- | --- | --- | --- |
| Always cloud | 100.0% | 0.0127 | 27.3% | 95.4% | 308.0 |
| Late gate | 99.9% | 0.0127 | 27.2% | 95.3% | 40.0 |
| Early gate | 99.8% | 0.0129 | 27.3% | 95.0% | 39.9 |
| Raw cascade | 99.8% | 0.6169 | 76.6% | 2.6% | 307.4 |
| Local tree | 0.0% | 0.7302 | 99.8% | 31.3% | 0.0 |

### Table 9. Final per-class recall on the independent file

| System | Benign | Hulk | Slowhttptest | Slowloris |
| --- | --- | --- | --- | --- |
| Always cloud | 4.6% | 0.0% | 26.0% | 12.0% |
| Late gate | 4.7% | 0.0% | 26.0% | 12.0% |
| Early gate | 5.0% | 0.0% | 26.0% | 12.0% |
| Raw cascade | 97.4% | 75.5% | 65.0% | 34.8% |
| Local tree | 68.7% | 96.9% | 64.4% | 34.8% |

The early gate changed forwarding by -0.13 percentage points and macro-F1 by +0.0002 relative to the late gate. Exact-vector screening found 0 USB records matching the CIC fitting or calibration draw. After screening, early and late macro-F1 remained 0.0129 and 0.0127. The appendix gives exact confusion counts, including rare correct predictions rounded to 0.0% in Table 9.

<!-- page -->

## 6.1  Sensitivity to the training seed

After observing the primary external result, we repeated the frozen specification with the other four original CIC training seeds. Each fit used the same CIC data partition, per-class training budget, source-only fitting rules and calibration procedure. For each additional seed, we first reconstructed the two natural CIC holdouts and verified 12 confusion matrices against the original score files. All five models per seed then scored the full supported USB cohort. This follow-up varies the trained model while holding the external collection fixed.

### Table 9b. USB results across the five original CIC training seeds

| System | Macro-F1 ± SD | F1 range | Forward ± SD | Benign FPR ± SD | Attack recall ± SD |
| --- | --- | --- | --- | --- | --- |
| Always cloud | 0.008 ± 0.004 | 0.003–0.013 | 1.000 ± 0.000 | 0.960 ± 0.034 | 0.336 ± 0.124 |
| Late gate | 0.008 ± 0.004 | 0.003–0.013 | 0.998 ± 0.001 | 0.958 ± 0.032 | 0.336 ± 0.125 |
| Early gate | 0.008 ± 0.004 | 0.003–0.013 | 0.997 ± 0.002 | 0.955 ± 0.033 | 0.335 ± 0.123 |
| Raw cascade | 0.519 ± 0.119 | 0.365–0.617 | 0.997 ± 0.002 | 0.334 ± 0.312 | 0.762 ± 0.005 |
| Local tree | 0.415 ± 0.197 | 0.187–0.730 | 0.000 ± 0.000 | 0.852 ± 0.301 | 0.988 ± 0.009 |

### Table 9c. Paired changes when moving the gate before compression

| Evaluation | Forwarded change in percentage points | Macro-F1 change |
| --- | --- | --- |
| CIC 2017 | -50.849 ± 5.133 | 0.063 ± 0.009 |
| CIC 2018 | -49.423 ± 1.088 | 0.038 ± 0.010 |
| USB | -0.139 ± 0.227 | 0.000 ± 0.000 |

Each difference compares early and late routing on the same rows with the same seed. Negative forwarding differences mean less cloud traffic. The standard deviations reflect fitting variability conditional on the fixed capture. The primary seed-11 confusion counts remain the basis for the external per-class and model-size discussion.

The compressed systems remained weak across all five seeds. Mean macro-F1 was 0.008 for early routing, 0.519 for the raw cascade and 0.415 for the local tree. The tree ranked first for the deployed seed, while the raw cascade had the higher five-seed mean. The simpler systems’ errors varied substantially with the training draw.

<!-- page -->

## 7  Communication and decision time

Two processes exchanged request and response frames over localhost TCP on a Windows workstation with an AMD Ryzen 9 5900HS (eight cores, 16 logical processors). The benchmark used the same five-class seed-11 model as the external evaluation. One serial client consumed stored 2018 test features. Each configuration discarded eight warm-up batches, then timed 400 batch-one requests or 100 batches of 128. Timing covers client preprocessing, conditional routing, serialization, server inference and reply. Each live decision matched its frozen offline counterpart.

### Table 10. Warm latency per batch and application traffic per input flow

| Batch | System | p50 ms | p95 ms | p99 ms | Flows/s | Bytes/flow |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Always cloud | 19.36 | 25.48 | 28.35 | 52 | 317.00 |
| 1 | Late gate | 18.45 | 24.16 | 28.58 | 60 | 41.16 |
| 1 | Early gate | 1.37 | 21.44 | 24.24 | 138 | 18.01 |
| 1 | Local tree | 0.83 | 1.35 | 1.68 | 1,115 | 0.00 |
| 128 | Always cloud | 17.31 | 23.47 | 24.38 | 7,103 | 309.06 |
| 128 | Late gate | 19.59 | 25.66 | 32.00 | 6,421 | 34.48 |
| 128 | Early gate | 17.78 | 24.18 | 39.52 | 6,758 | 14.56 |
| 128 | Local tree | 0.78 | 1.20 | 1.41 | 155,060 | 0.00 |

The serialized late edge bundle occupies 37,232 bytes, the early bundle 37,536 bytes, and the cloud RF 1,708,817 bytes. Both edge sizes include the scaler, encoder, logistic model, cutoff and schema. File size measures storage. Process memory, flow acquisition, power, WAN headers and WAN delay were outside the experiment. Batch-one latency has a long tail because remote decisions take the longer path. At batch 128, early routing reduced application traffic but had a higher p99 than always-cloud inference.

As external systems context, Kuo and Wu measured 26.66 microseconds per flow averaged over a large inference workload on a Cortex-A53 Raspberry Pi 3 [7, Table 16]. Their hardware, input workload and timing boundary differ from our serial request-response path. A direct speed ratio would combine incompatible measurements.

<!-- page -->

## 8  Interpretation and availability

The external failure persists when the gate is bypassed. The always-cloud AE forest scored 0.0127 on USB. Keeping the early routing decisions and changing the cloud input to raw features raised macro-F1 to 0.617. The local tree reached 0.730 while falsely flagging 31.3% of benign flows. The raw cascade falsely flagged 2.6%. A post hoc input-range check found that 99.9% of eligible USB records exceeded a CIC training minimum or maximum in at least one feature. This documents a difference in input support. It does not isolate its cause.

The corrected CIC releases reprocess the original acquisitions. The independent USB acquisition tests the combined effects of a different network, extractor, class mixture and traffic generation process. It cannot identify which factor caused a score change. The primary USB evaluation used the existing deployment seed. The five-seed follow-up measures variation across fits on this same external collection. Neither design estimates population-wide performance across networks. Distinct feature vectors can still come from related sessions, even with exact-vector grouping.

The five-class and four-class experiments address different label questions. Matching feature names does not establish identical extractor semantics. All models assign a known label, so these experiments measure closed-set classification. The occurrence ratios reflect the selected releases. The measured implementation starts with a completed flow. Live gateway detection latency, physical-device throughput, energy, and mitigation effectiveness require other measurements.

## Conclusion

Routing before compression cut forwarding substantially on the two represented CIC environments. On USB nearly every flow was forwarded, and the compressed classifier misclassified almost every Hulk flow. The raw cascade and the local tree remained substantially more accurate, with different false-alarm costs. For this pipeline, a low communication cost on an in-domain benchmark gives little evidence that the same routing or recognition behavior will survive a change of acquisition.

## Code and data availability

The accompanying package includes the Python implementation and pinned environment, model bundles for the frozen prototype, original and corrected split manifests, raw-derived score tables, bootstrap replicates and input checksums. The reproduction guide provides commands for verifying results, rescoring USB and retraining from the source datasets. Public data are available from the CIC publishers [8, 9], the DistriNet correction project [4] and the University of Sannio [10]. Source data are distributed by their maintainers.

<!-- page -->

## References

[1] B. H. Alrashid, M. Alwadi and Q. Abu Al-Haija. Hybrid-Pipeline-Based Detection and Classification of HTTP Slow Denial-of-Service Attacks Using Radial Basis Function Neural Networks. Journal of Cybersecurity and Privacy 6, article 64 (2026). https://doi.org/10.3390/jcp6020064

[2] M. Cantone, C. Marrocco and A. Bria. Machine Learning in Network Intrusion Detection: A Cross-Dataset Generalization Study. IEEE Access (2024). https://doi.org/10.1109/ACCESS.2024.3472907

[3] G. Engelen, V. Rimmer and W. Joosen. Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study. IEEE Security and Privacy Workshops, pp. 7–12 (2021). https://doi.org/10.1109/SPW53761.2021.00009

[4] L. Liu, G. Engelen, T. Lynar, D. Essam and W. Joosen. Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE CNS, pp. 254–262 (2022). https://intrusion-detection.distrinet-research.be/CNS2022/

[5] S. Teerapittayanon, B. McDanel and H. T. Kung. Distributed Deep Neural Networks over the Cloud, the Edge and End Devices. IEEE ICDCS (2017). https://arxiv.org/abs/1709.01921

[6] X. Tong, Y. Feng and J. J. Li. Neyman-Pearson classification algorithms and NP receiver operating characteristics. Science Advances (2018). https://doi.org/10.1126/sciadv.aao1659

[7] C. W. Kuo and C. X. Wu. A Lightweight Two-Stage Intrusion Detection Framework Optimized for Edge-Based IoT Environments. Computers, Materials & Continua (2026). https://doi.org/10.32604/cmc.2026.076767

[8] Canadian Institute for Cybersecurity. Intrusion Detection Evaluation Dataset (CIC-IDS2017). University of New Brunswick. https://www.unb.ca/cic/datasets/ids-2017.html

[9] Communications Security Establishment and Canadian Institute for Cybersecurity. CSE-CIC-IDS2018 on AWS. University of New Brunswick. https://www.unb.ca/cic/datasets/ids-2018.html

[10] M. Catillo, A. Del Vecchio, L. Ocone, A. Pecchia and U. Villano. USB-IDS-1: a Public Multilayer Dataset of Labeled Network Flows for IDS Evaluation. IEEE/IFIP DSN Workshops (2021). https://idsdata.ding.unisannio.it/usbids1.html
