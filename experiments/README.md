# Reproduce the experiments

**Author** — Mazhar Shamraiz, MS Cybersecurity, Quaid-e-Azam University, Islamabad

**Co-Author** — Hanzla Nouman

Run commands from the repository root. The published evidence can be verified with standard-library Python 3.11 on any platform. Model fitting and manuscript regeneration use the project's Windows x64 Python 3.11 environment and pinned package versions.

| Experiment | Protocol and implementation | Saved evidence |
| --- | --- | --- |
| Historical single-year and pooled reproduction | [Runbook](../docs/RUNBOOK.md), [configs](../configs) | [Historical comparisons](../docs/COMPARISON.md) |
| CIC training, transfer and routing | [CIC protocol](cic-protocol.md), [stage runner](../scripts/review_study.ps1) | [Classification](../evidence/cic/classification.csv), [routing](../evidence/cic/routing.csv) |
| Corrected labels, early gate and system cost | [Sensitivity](../scripts/review_sensitivity.py), [early gate](../scripts/review_hybrid.py), [benchmark](../scripts/review_benchmark.py) | [Corrected results](../evidence/cic/corrected_results.csv), [benchmark](../evidence/cic/benchmark.json) |
| Independent USB test and additional seeds | [External protocol](usb-protocol.md), [stage runner](../scripts/supervisor_run.ps1) | [Primary scores](../evidence/usb/external_scores.csv), [seed panel](../evidence/usb/external_seed_panel.csv) |

## Regenerate the manuscript tables from a clone

The first command installs the locked dependencies without requiring the training CSVs. The second generates both Markdown documents and the two gate diagrams. Copy the accompanying diagnostic figures alongside them for the appendix.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -SkipDataCheck
if ($LASTEXITCODE) { throw 'Environment setup failed' }
$draft = 'artifacts/validation/manuscript-replay'
powershell -ExecutionPolicy Bypass -File scripts/supervisor_run.ps1 paper evidence/cic evidence/usb -Destination $draft
if ($LASTEXITCODE) { throw 'Manuscript generation failed' }
Copy-Item paper/domains.svg,paper/routing.svg -Destination $draft
powershell -ExecutionPolicy Bypass -File scripts/test.ps1
```

## Train from source data

1. Obtain the Wednesday MachineLearningCVE CSV from [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) and the February 15 and 16 TrafficForML CSVs from [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html). Place them at the three relative paths in [data.json](../evidence/cic/data.json).
2. The corrected stage fetches the three corrected CSVs and verifies archive lengths and CRCs. Allow approximately 7.5 GB for the extracted files. [Corrected release](https://intrusion-detection.distrinet-research.be/CNS2022/) · [Expected digests](../evidence/cic/corrected_data.json)
3. Run the following after setup. Choose a new output directory for each independent run. The first stage assigns exact-vector groups to training, calibration and test before sampling. The fit stage trains five seeds. Later stages perform the diagnostics, sensitivity studies, localhost benchmark and CIC report.

```powershell
$inputs = Get-Content evidence/cic/data.json -Raw | ConvertFrom-Json
foreach ($inputFile in $inputs.files) {
    if ((Get-FileHash -LiteralPath $inputFile.path -ErrorAction Stop).Hash -ne $inputFile.sha256) {
        throw "Input checksum differs for $($inputFile.path)"
    }
}
$cic = 'artifacts/validation/cic-replication'
foreach ($stage in 'prepare','fit','diagnostics','corrected','sensitivity','hybrid','benchmark','report') {
    powershell -ExecutionPolicy Bypass -File scripts/review_study.ps1 $stage $cic
    if ($LASTEXITCODE) { throw "Failed at $stage" }
}
```

## Evaluate the independent acquisition

Use the completed CIC run from the preceding section. The first external stage reconstructs the raw forest and verifies its CIC decisions. The score stage freezes the seed-11 models for inference on USB. The seeds stage repeats the comparison for the other four original seeds. [USB-IDS-1 publisher](https://idsdata.ding.unisannio.it/usbids1.html)

```powershell
$usb = 'data/usbids1/USB-IDS-1-TEST.csv.gz'
$source = Get-Content evidence/usb/external_provenance.json -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Force data/usbids1 | Out-Null
if (-not (Test-Path -LiteralPath $usb)) {
    curl.exe --fail --location --retry 3 --output $usb $source.url
    if ($LASTEXITCODE) { throw 'USB download failed' }
}
if ((Get-FileHash -LiteralPath $usb).Hash -ne $source.sha256) { throw 'USB release checksum differs' }
$external = 'artifacts/validation/usb-replication'
foreach ($stage in 'freeze','score','seeds') {
    powershell -ExecutionPolicy Bypass -File scripts/supervisor_run.ps1 $stage $cic $external -InputCsv $usb
    if ($LASTEXITCODE) { throw "Failed at $stage" }
}
```

Compare generated `external_scores.csv` and `external_seed_panel.csv` with the files in `evidence/usb/`. Numerical reproducibility depends on the fitted models and environment. The recorded reference replay matched both files byte for byte. Timing varies by host and load.
