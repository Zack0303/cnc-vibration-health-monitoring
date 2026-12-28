# Step 2 — Leakage-Free Benchmark Splits & Shortcut Audit Report

## 1. Benchmark Split Coverage (`train / cal / test`)

All splits operate strictly at file-level (`sample_id`) with zero overlap, and reserve 20% of non-test samples as a stratified calibration set (`cal`) for Step 4 Conformal Prediction.

| benchmark         | fold_id           | train_n (bad)   | cal_n (bad)   | test_n (bad)   | test_bad_rate   | test_scope                         |
|:------------------|:------------------|:----------------|:--------------|:---------------|:----------------|:-----------------------------------|
| random_stratified | fold_0            | 1088 (45)       | 273 (11)      | 341 (14)       | 4.11%           | all machines / ops / timeframes    |
| random_stratified | fold_1            | 1088 (45)       | 273 (11)      | 341 (14)       | 4.11%           | all machines / ops / timeframes    |
| random_stratified | fold_2            | 1089 (45)       | 273 (11)      | 340 (14)       | 4.12%           | all machines / ops / timeframes    |
| random_stratified | fold_3            | 1089 (45)       | 273 (11)      | 340 (14)       | 4.12%           | all machines / ops / timeframes    |
| random_stratified | fold_4            | 1089 (45)       | 273 (11)      | 340 (14)       | 4.12%           | all machines / ops / timeframes    |
| temporal_drift    | 2019_to_2020_2021 | 689 (42)        | 173 (11)      | 840 (17)       | 2.02%           | 2020-02, 2020-08, 2021-02, 2021-08 |
| temporal_drift    | 2019_2020_to_2021 | 986 (42)        | 247 (11)      | 469 (17)       | 3.62%           | 2021-02, 2021-08                   |
| lomo              | test_M01          | 946 (29)        | 237 (7)       | 519 (34)       | 6.55%           | M01                                |
| lomo              | test_M02          | 846 (34)        | 212 (9)       | 644 (27)       | 4.19%           | M02                                |
| lomo              | test_M03          | 930 (49)        | 233 (12)      | 539 (9)        | 1.67%           | M03                                |
| group_operation   | fold_0            | 1088 (46)       | 273 (11)      | 341 (13)       | 3.81%           | OP02, OP03, OP08                   |
| group_operation   | fold_1            | 1022 (43)       | 256 (11)      | 424 (16)       | 3.77%           | OP05, OP06, OP11, OP13             |
| group_operation   | fold_2            | 1145 (42)       | 287 (11)      | 270 (17)       | 6.30%           | OP04, OP07                         |
| group_operation   | fold_3            | 1152 (45)       | 288 (11)      | 262 (14)       | 5.34%           | OP01, OP10                         |
| group_operation   | fold_4            | 1037 (48)       | 260 (12)      | 405 (10)       | 2.47%           | OP00, OP09, OP12, OP14             |

## 2. Shortcut & Confounder Audit (Metadata-Only Probes)

Each probe fits a balanced Logistic Regression using **ONLY non-vibration metadata** (zero access to dynamic vibration waveforms). Random guessing gives `ROC-AUC = 0.50` and `PR-AUC ≈ test_prevalence` (~0.02–0.04).

### Mean ROC-AUC by Benchmark × Shortcut Probe

| benchmark         |   dtype_only |   duration_only |   dc_offset_only |   all_shortcuts |
|:------------------|-------------:|----------------:|-----------------:|----------------:|
| random_stratified |       0.8397 |          0.6389 |           0.7411 |          0.8354 |
| temporal_drift    |       0.5217 |          0.5547 |           0.2568 |          0.501  |
| lomo              |       0.7865 |          0.6671 |           0.4571 |          0.8048 |
| group_operation   |       0.85   |          0.7326 |           0.7407 |          0.8382 |

### Mean PR-AUC by Benchmark × Shortcut Probe

| benchmark         |   dtype_only |   duration_only |   dc_offset_only |   all_shortcuts |
|:------------------|-------------:|----------------:|-----------------:|----------------:|
| random_stratified |       0.2776 |          0.2611 |           0.4323 |          0.3732 |
| temporal_drift    |       0.0292 |          0.1832 |           0.019  |          0.0302 |
| lomo              |       0.2104 |          0.3004 |           0.0866 |          0.294  |
| group_operation   |       0.2691 |          0.507  |           0.5094 |          0.382  |

### Detailed Probe Summary

| benchmark         | probe          |   mean_roc_auc |   std_roc_auc |   mean_pr_auc |   baseline_prevalence |
|:------------------|:---------------|---------------:|--------------:|--------------:|----------------------:|
| random_stratified | dtype_only     |         0.8397 |        0.0488 |        0.2776 |                0.0412 |
| random_stratified | duration_only  |         0.6389 |        0.1098 |        0.2611 |                0.0412 |
| random_stratified | dc_offset_only |         0.7411 |        0.102  |        0.4323 |                0.0412 |
| random_stratified | all_shortcuts  |         0.8354 |        0.0771 |        0.3732 |                0.0412 |
| temporal_drift    | dtype_only     |         0.5217 |        0.0338 |        0.0292 |                0.0282 |
| temporal_drift    | duration_only  |         0.5547 |        0.0003 |        0.1832 |                0.0282 |
| temporal_drift    | dc_offset_only |         0.2568 |        0.0678 |        0.019  |                0.0282 |
| temporal_drift    | all_shortcuts  |         0.501  |        0.0366 |        0.0301 |                0.0282 |
| lomo              | dtype_only     |         0.7865 |        0.1187 |        0.2104 |                0.0414 |
| lomo              | duration_only  |         0.6671 |        0.065  |        0.3004 |                0.0414 |
| lomo              | dc_offset_only |         0.4571 |        0.3488 |        0.0866 |                0.0414 |
| lomo              | all_shortcuts  |         0.8048 |        0.0806 |        0.294  |                0.0414 |
| group_operation   | dtype_only     |         0.85   |        0.088  |        0.2691 |                0.0434 |
| group_operation   | duration_only  |         0.7326 |        0.1091 |        0.507  |                0.0434 |
| group_operation   | dc_offset_only |         0.7407 |        0.0998 |        0.5094 |                0.0434 |
| group_operation   | all_shortcuts  |         0.8382 |        0.0863 |        0.382  |                0.0434 |

## 3. Per-Fold Shortcut Results (Temporal & LOMO Breakdown)

| benchmark      | fold_id           | probe          |   test_n |   test_bad |   test_prevalence |   roc_auc |   pr_auc |
|:---------------|:------------------|:---------------|---------:|-----------:|------------------:|----------:|---------:|
| temporal_drift | 2019_to_2020_2021 | dtype_only     |      840 |         17 |            0.0202 |    0.5456 |   0.0222 |
| temporal_drift | 2019_to_2020_2021 | duration_only  |      840 |         17 |            0.0202 |    0.5545 |   0.1642 |
| temporal_drift | 2019_to_2020_2021 | dc_offset_only |      840 |         17 |            0.0202 |    0.2088 |   0.0126 |
| temporal_drift | 2019_to_2020_2021 | all_shortcuts  |      840 |         17 |            0.0202 |    0.5268 |   0.0242 |
| temporal_drift | 2019_2020_to_2021 | dtype_only     |      469 |         17 |            0.0362 |    0.4978 |   0.0362 |
| temporal_drift | 2019_2020_to_2021 | duration_only  |      469 |         17 |            0.0362 |    0.5549 |   0.2022 |
| temporal_drift | 2019_2020_to_2021 | dc_offset_only |      469 |         17 |            0.0362 |    0.3047 |   0.0255 |
| temporal_drift | 2019_2020_to_2021 | all_shortcuts  |      469 |         17 |            0.0362 |    0.4751 |   0.0361 |
| lomo           | test_M01          | dtype_only     |      519 |         34 |            0.0655 |    0.8734 |   0.2703 |
| lomo           | test_M01          | duration_only  |      519 |         34 |            0.0655 |    0.62   |   0.2847 |
| lomo           | test_M01          | dc_offset_only |      519 |         34 |            0.0655 |    0.8295 |   0.1793 |
| lomo           | test_M01          | all_shortcuts  |      519 |         34 |            0.0655 |    0.8479 |   0.5479 |
| lomo           | test_M02          | dtype_only     |      644 |         27 |            0.0419 |    0.8349 |   0.3352 |
| lomo           | test_M02          | duration_only  |      644 |         27 |            0.0419 |    0.6401 |   0.21   |
| lomo           | test_M02          | dc_offset_only |      644 |         27 |            0.0419 |    0.404  |   0.0703 |
| lomo           | test_M02          | all_shortcuts  |      644 |         27 |            0.0419 |    0.8547 |   0.3012 |
| lomo           | test_M03          | dtype_only     |      539 |          9 |            0.0167 |    0.6513 |   0.0257 |
| lomo           | test_M03          | duration_only  |      539 |          9 |            0.0167 |    0.7413 |   0.4064 |
| lomo           | test_M03          | dc_offset_only |      539 |          9 |            0.0167 |    0.1379 |   0.0102 |
| lomo           | test_M03          | all_shortcuts  |      539 |          9 |            0.0167 |    0.7119 |   0.0329 |
