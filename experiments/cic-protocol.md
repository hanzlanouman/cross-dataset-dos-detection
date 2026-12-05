# Conference revision protocol

The paper asks whether one gateway cutoff that preserves empirical sensitivity for every labeled attack subtype improves final detection enough to justify the extra cloud traffic. The test is a paired comparison on CIC flow records. The candidate contribution is the evaluation of this routing decision under dataset shift, duplicate control and known label defects. Threshold calibration itself has substantial prior work. [Tong et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)

## Questions and design

1. How well do source-trained classifiers transfer in both directions? Report five-class macro-F1, per-class recall, confusion and accuracy, with separate columns for each target.
2. What does compression contribute at fixed training size? Cross raw 77 features, PCA-10 and AE-10 with RF, LightGBM and RBF. Compare each source alone (1,000 rows/class) to pooled data at the same budget (500 rows/class/domain) and at twice the budget. Include a depth-eight raw decision tree as a low-cost reference and a held-out linear probe predicting dataset identity.
3. How does calibration per attack subtype change the smallest gate recall across attack types, the fraction forwarded, and the final five-class decisions? Use the same RF and logistic gate for both rules. Fit the cutoff on calibration data from represented domains, targeting 99% empirical gate recall. Test the frozen value on both years. The five-class benchmark and a separately retrained four-class sensitivity arm omitting SlowHTTPTest use the same partition rule.
4. What size, traffic and response time does conditional execution actually require? Compare an always-cloud raw-input baseline with a local encoder and gate that send only flagged ten-float vectors. Measure warmed batch-1 response time separately from batched throughput on localhost.

The split unit is the 77-feature vector in the cleaned float32 representation. Hash groups globally before sampling. Place hash buckets 0–69 in training, 70–84 in calibration and 85–99 in test. This preserves equivalent vectors across years in the same partition. File and original parsed record index identify occurrences. Separate sessions with identical observed features are intentionally grouped. Different vectors from one session can still cross partitions.

Fix five training seeds (11, 23, 37, 53, 71), one split, calibration draw (103) and test draw (101). Evaluate a simple random 20,000-occurrence sample per year from each eligible holdout for capture-prevalence results and a 500-per-class view for balanced reporting. These are two views of one holdout. Select calibration records by simple random sampling, up to 20,000 per represented year. Fit every scaler and representation only on the selected training rows. Predeclare model settings and epoch count to avoid fold selection. Refit each representation, gate and classifier for every training seed and domain arm. Report mean and sample SD across paired training repetitions. This SD describes training variability conditional on this split.

The AE uses 77–64–32–10 with a mirrored decoder, ReLU hidden layers, linear latent output and sigmoid reconstruction. Train 20 epochs with Adam, MSE, learning rate 0.001 and batch size 128. Fit PCA with full SVD. RF uses 64 trees and depth 16. LightGBM uses 60 boosting rounds and 31 leaves. RBF uses 128 Gaussian centers, sigma 1.5 and ridge 1e-5. These fixed budgets make the comparisons reproducible on the available workstation. The original paper's AE widths and historical 2,000-center RBF remain documented in the audit.

## Reproduction

From the repository root, use a new output directory for each independent reproduction. The first stage refuses to overwrite an existing cohort.

```powershell
$out = 'artifacts/validation/conference-revision-replication'
foreach ($stage in 'prepare','fit','diagnostics','corrected','sensitivity','hybrid','benchmark','report') {
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/review_study.ps1 $stage $out
    if ($LASTEXITCODE) { throw "Failed at $stage" }
}
```

Input CSVs are the 2017 MachineLearningCVE Wednesday file and the 2018 DoS files for February 15 and 16. The run writes their SHA-256 digests and the canonical feature order in data.json. The manifest contains source record indices, hash groups, partitions and labels. The model comparison files contain all seeds and confusion counts. The calibration rule sorts attack scores, selects the element at zero-based index floor(n/100), and takes the minimum class cutoff for the subtype policy. Flagging on equality handles ties. Binary attack detection and correct subtype identification have separate metrics.

The corrected sensitivity stage uses the same three acquisition days from the DistriNet re-extractions. The downloader checks the mirror's uncompressed lengths and CRCs against the maintainers' archive directories. It requires about 7.5 GB for the three local CSVs. The four-label diagnostic retains up to 8,000 randomly selected occurrences per year/class and then partitions global feature groups for a balanced RF comparison. It omits attempted categories.

After inspecting the original holdout results we added the exploratory hybrid stage. It applies the raw-feature gate before the encoder, encodes flagged flows only, and uses the same AE/RF cloud classifier. Its holdout comparisons require independent confirmation. The benchmark also includes a fully local depth-eight tree.
