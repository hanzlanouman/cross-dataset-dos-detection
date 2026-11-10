# CSE-CIC-IDS2018 Schema & Harmonization Reference

**Purpose:** ground-truth reference for the cross-dataset extension (CICIDS2017 → CSE-CIC-IDS2018).
All facts below were verified directly against the downloaded CSVs (not from memory).

## Downloaded files

Location: `data/CICIDS2018/` (gitignored, like the 2017 data).

| File | Size | Columns | Labels (verified counts) |
|---|---|---|---|
| `Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv` | 358.5 MB | 80 | `Benign` 996,077 · `DoS attacks-GoldenEye` 41,508 · `DoS attacks-Slowloris` 10,990 |
| `Friday-16-02-2018_TrafficForML_CICFlowMeter.csv` | 318.3 MB | 80 | `Benign` 446,772 · `DoS attacks-Hulk` 461,912 · `DoS attacks-SlowHTTPTest` 139,890 · *(stray `Label` header row ×1)* |

These two days hold all four DoS classes + Benign — the same 5-class set as the 2017 reproduction.
Skip `Thuesday-20-02-2018` (sic) — it is the 4 GB volumetric DDoS-LOIC day, not slow-DoS.

## Column layout (both files, identical — 80 columns)

Order: `Dst Port, Protocol, Timestamp, Flow Duration, ... , Idle Min, Label`
(79 feature columns + `Label`). **Both files share the exact same header** — the historically-reported
"Thursday has extra Flow ID/IP columns" quirk does **not** apply to these two day-files.

### Columns that must be DROPPED before modeling
- `Timestamp` — datetime string, non-numeric.
- `Protocol` — present in 2018 but **not** in the 2017 77-feature set → drop for cross-dataset alignment.
- After dropping these two, the remaining 77 features map 1:1 onto the 2017 feature space (table below).

## Verified data-quality gotchas (handle in prep)
1. **Stray repeated header row** in `Friday-16-02-2018` → one row has `Label == "Label"`. Drop rows where `Label == "Label"` before any numeric coercion.
2. **Inf / NaN** values (e.g. `Flow Bytes/s`, `Flow Packets/s` divide-by-zero) — reuse the existing
   2017 cleaning: `to_numeric(errors="coerce")` → replace `±inf` with NaN → drop rows with any NaN.
3. **Negative sentinel values** can appear; the MinMax scaler handles range, but verify no absurd
   outliers dominate after scaling (spot-check min/max like the 2017 path does).

## Label harmonization (2018 → canonical / 2017)

| 2018 label string | Canonical class | 2017 label string |
|---|---|---|
| `Benign` | BENIGN | `BENIGN` |
| `DoS attacks-Slowloris` | DoS_Slowloris | `DoS slowloris` |
| `DoS attacks-SlowHTTPTest` | DoS_SlowHTTPTest | `DoS Slowhttptest` |
| `DoS attacks-Hulk` | DoS_Hulk | `DoS Hulk` |
| `DoS attacks-GoldenEye` | DoS_GoldenEye | `DoS GoldenEye` |

## Feature harmonization (2018 abbreviated → 2017 canonical name)

All 77 canonical (2017) features have a direct 2018 counterpart. Map 2018 → 2017, then reorder to
the 2017 `feature_list.csv` order so a 2017-trained model/scaler accepts 2018 inputs unchanged.

| 2018 column | 2017 canonical column |
|---|---|
| `Dst Port` | `Destination Port` |
| `Flow Duration` | `Flow Duration` |
| `Tot Fwd Pkts` | `Total Fwd Packets` |
| `Tot Bwd Pkts` | `Total Backward Packets` |
| `TotLen Fwd Pkts` | `Total Length of Fwd Packets` |
| `TotLen Bwd Pkts` | `Total Length of Bwd Packets` |
| `Fwd Pkt Len Max` | `Fwd Packet Length Max` |
| `Fwd Pkt Len Min` | `Fwd Packet Length Min` |
| `Fwd Pkt Len Mean` | `Fwd Packet Length Mean` |
| `Fwd Pkt Len Std` | `Fwd Packet Length Std` |
| `Bwd Pkt Len Max` | `Bwd Packet Length Max` |
| `Bwd Pkt Len Min` | `Bwd Packet Length Min` |
| `Bwd Pkt Len Mean` | `Bwd Packet Length Mean` |
| `Bwd Pkt Len Std` | `Bwd Packet Length Std` |
| `Flow Byts/s` | `Flow Bytes/s` |
| `Flow Pkts/s` | `Flow Packets/s` |
| `Flow IAT Mean` | `Flow IAT Mean` |
| `Flow IAT Std` | `Flow IAT Std` |
| `Flow IAT Max` | `Flow IAT Max` |
| `Flow IAT Min` | `Flow IAT Min` |
| `Fwd IAT Tot` | `Fwd IAT Total` |
| `Fwd IAT Mean` | `Fwd IAT Mean` |
| `Fwd IAT Std` | `Fwd IAT Std` |
| `Fwd IAT Max` | `Fwd IAT Max` |
| `Fwd IAT Min` | `Fwd IAT Min` |
| `Bwd IAT Tot` | `Bwd IAT Total` |
| `Bwd IAT Mean` | `Bwd IAT Mean` |
| `Bwd IAT Std` | `Bwd IAT Std` |
| `Bwd IAT Max` | `Bwd IAT Max` |
| `Bwd IAT Min` | `Bwd IAT Min` |
| `Fwd PSH Flags` | `Fwd PSH Flags` |
| `Bwd PSH Flags` | `Bwd PSH Flags` |
| `Fwd URG Flags` | `Fwd URG Flags` |
| `Bwd URG Flags` | `Bwd URG Flags` |
| `Fwd Header Len` | `Fwd Header Length` |
| `Bwd Header Len` | `Bwd Header Length` |
| `Fwd Pkts/s` | `Fwd Packets/s` |
| `Bwd Pkts/s` | `Bwd Packets/s` |
| `Pkt Len Min` | `Min Packet Length` |
| `Pkt Len Max` | `Max Packet Length` |
| `Pkt Len Mean` | `Packet Length Mean` |
| `Pkt Len Std` | `Packet Length Std` |
| `Pkt Len Var` | `Packet Length Variance` |
| `FIN Flag Cnt` | `FIN Flag Count` |
| `SYN Flag Cnt` | `SYN Flag Count` |
| `RST Flag Cnt` | `RST Flag Count` |
| `PSH Flag Cnt` | `PSH Flag Count` |
| `ACK Flag Cnt` | `ACK Flag Count` |
| `URG Flag Cnt` | `URG Flag Count` |
| `CWE Flag Count` | `CWE Flag Count` |
| `ECE Flag Cnt` | `ECE Flag Count` |
| `Down/Up Ratio` | `Down/Up Ratio` |
| `Pkt Size Avg` | `Average Packet Size` |
| `Fwd Seg Size Avg` | `Avg Fwd Segment Size` |
| `Bwd Seg Size Avg` | `Avg Bwd Segment Size` |
| `Fwd Byts/b Avg` | `Fwd Avg Bytes/Bulk` |
| `Fwd Pkts/b Avg` | `Fwd Avg Packets/Bulk` |
| `Fwd Blk Rate Avg` | `Fwd Avg Bulk Rate` |
| `Bwd Byts/b Avg` | `Bwd Avg Bytes/Bulk` |
| `Bwd Pkts/b Avg` | `Bwd Avg Packets/Bulk` |
| `Bwd Blk Rate Avg` | `Bwd Avg Bulk Rate` |
| `Subflow Fwd Pkts` | `Subflow Fwd Packets` |
| `Subflow Fwd Byts` | `Subflow Fwd Bytes` |
| `Subflow Bwd Pkts` | `Subflow Bwd Packets` |
| `Subflow Bwd Byts` | `Subflow Bwd Bytes` |
| `Init Fwd Win Byts` | `Init_Win_bytes_forward` |
| `Init Bwd Win Byts` | `Init_Win_bytes_backward` |
| `Fwd Act Data Pkts` | `act_data_pkt_fwd` |
| `Fwd Seg Size Min` | `min_seg_size_forward` |
| `Active Mean` | `Active Mean` |
| `Active Std` | `Active Std` |
| `Active Max` | `Active Max` |
| `Active Min` | `Active Min` |
| `Idle Mean` | `Idle Mean` |
| `Idle Std` | `Idle Std` |
| `Idle Max` | `Idle Max` |
| `Idle Min` | `Idle Min` |

2018-only columns NOT mapped (dropped): `Protocol`, `Timestamp`.
2017-only column already handled in the 2017 pipeline: duplicate `Fwd Header Length.1` (dropped there;
2018 has no duplicate).

## Class balancing for 2018

Combined across both day-files: min class is `DoS attacks-Slowloris` = **10,990**. Downsample every
class to 10,990 (method-faithful, same as the 2017 path) → balanced set ≈ **54,950 rows × 77 features**.
Then stratified 80/20 split, MinMax scale, encode labels — identical to the 2017 prep.

## Cross-dataset scoring rule (do not violate)
Fit the `MinMaxScaler` and freeze the feature order on the **training** dataset; apply that *same*
scaler/order to the other dataset. Never refit the scaler on the test-domain dataset — that leaks
target-domain statistics and invalidates the generalization measurement.
