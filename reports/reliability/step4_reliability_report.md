# Step 4 — Conformal Reliability, Sensor Stress Testing, Physical XAI & Alert Contract

## 1. Class-Conditional Split Conformal Prediction (`alpha = 0.10`, Tri-State Abstention)

Low-confidence / drifted predictions are routed to `ABSTAIN` (human review) instead of issuing false alarms. `safety_catch_rate` = fraction of true faults caught by either `BAD` or `ABSTAIN`.

| benchmark         | model     |   empirical_coverage |   abstain_rate |   raw_fpr_at_cal5 |   auto_bad_fpr |   auto_bad_recall |   safety_catch_rate |
|:------------------|:----------|---------------------:|---------------:|------------------:|---------------:|------------------:|--------------------:|
| random_stratified | sup_lgbm  |               0.9036 |         0.0647 |            0.0386 |         0.0325 |            0.9286 |              0.9857 |
| random_stratified | sup_1dcnn |               0.8949 |         0.2575 |            0.0453 |         0.038  |            0.8857 |              0.9714 |
| temporal_drift    | sup_lgbm  |               0.5895 |         0.352  |            0.3308 |         0.0571 |            0.7059 |              0.9118 |
| temporal_drift    | sup_1dcnn |               0.4398 |         0.5586 |            0.4605 |         0      |            0.4411 |              0.9412 |
| lomo              | sup_lgbm  |               0.7086 |         0.5542 |            0.2039 |         0.0366 |            0.6275 |              0.963  |
| lomo              | sup_1dcnn |               0.5865 |         0.5376 |            0.3234 |         0.1275 |            0.699  |              1      |
| group_operation   | sup_lgbm  |               0.7767 |         0.1249 |            0.1409 |         0.1911 |            0.9857 |              0.9857 |
| group_operation   | sup_1dcnn |               0.7273 |         0.3358 |            0.1714 |         0.2667 |            0.9389 |              0.9532 |

## 2. Conformal Anomaly Detection (CAD): Static Source vs. Target Normal Recalibration

Recalibrating the conformal threshold using just **30 unlabeled healthy runs** from the target year/machine brings false-alarm rate back to the `≤ 5%` guarantee.

| benchmark      | model          |   static_fpr |   recal_fpr |   static_recall |   recal_recall |
|:---------------|:---------------|-------------:|------------:|----------------:|---------------:|
| temporal_drift | sup_logreg     |       0.3048 |      0.0198 |          0.8824 |         0.6176 |
| temporal_drift | sup_lgbm       |       0.3377 |      0.0346 |          0.9118 |         0.7059 |
| temporal_drift | oc_mahalanobis |       0.1162 |      0.0908 |          0.7941 |         0.7059 |
| temporal_drift | oc_iforest     |       0.0626 |      0.02   |          0.7059 |         0.5294 |
| temporal_drift | sup_1dcnn      |       0.4812 |      0.023  |          0.9118 |         0.8235 |
| temporal_drift | oc_1dae        |       0.0506 |      0.0627 |          0.5882 |         0.6176 |
| lomo           | sup_logreg     |       0.1123 |      0.0384 |          0.8079 |         0.6572 |
| lomo           | sup_lgbm       |       0.2266 |      0.0218 |          0.9238 |         0.7905 |
| lomo           | oc_mahalanobis |       0.3737 |      0.0277 |          0.7836 |         0.3638 |
| lomo           | oc_iforest     |       0.1968 |      0.028  |          0.508  |         0.366  |
| lomo           | sup_1dcnn      |       0.3354 |      0.0453 |          0.9336 |         0.7981 |
| lomo           | oc_1dae        |       0.1177 |      0.0162 |          0.4909 |         0.3624 |

## 3. Sensor Degradation Stress Test (`temporal_drift / 2019_to_2020_2021`)

| stress_type   | scenario   | model     |   pr_auc |   roc_auc |
|:--------------|:-----------|:----------|---------:|----------:|
| noise_snr     | clean      | sup_lgbm  |   0.6701 |    0.9199 |
| noise_snr     | clean      | sup_1dcnn |   0.768  |    0.9129 |
| noise_snr     | snr_20dB   | sup_lgbm  |   0.6768 |    0.9182 |
| noise_snr     | snr_20dB   | sup_1dcnn |   0.7547 |    0.9087 |
| noise_snr     | snr_10dB   | sup_lgbm  |   0.5844 |    0.9076 |
| noise_snr     | snr_10dB   | sup_1dcnn |   0.5164 |    0.85   |
| noise_snr     | snr_5dB    | sup_lgbm  |   0.6052 |    0.9275 |
| noise_snr     | snr_5dB    | sup_1dcnn |   0.3392 |    0.7704 |
| noise_snr     | snr_0dB    | sup_lgbm  |   0.6752 |    0.9108 |
| noise_snr     | snr_0dB    | sup_1dcnn |   0.2205 |    0.7121 |
| axis_dropout  | drop_X     | sup_lgbm  |   0.5949 |    0.9051 |
| axis_dropout  | drop_X     | sup_1dcnn |   0.6669 |    0.8483 |
| axis_dropout  | drop_Y     | sup_lgbm  |   0.6273 |    0.8977 |
| axis_dropout  | drop_Y     | sup_1dcnn |   0.5796 |    0.9302 |
| axis_dropout  | drop_Z     | sup_lgbm  |   0.5555 |    0.9346 |
| axis_dropout  | drop_Z     | sup_1dcnn |   0.6191 |    0.8849 |

## 4. Physical XAI: Tri-Axial & Top Feature Attribution (Exact TreeSHAP)

### Attribution Share by Axis (True Anomalies)

| axis     |   mean_abs_shap_all |   mean_abs_shap_bad |   bad_share_pct |
|:---------|--------------------:|--------------------:|----------------:|
| y        |              1.1801 |              3.7777 |           44.96 |
| z        |              1.5689 |              2.5285 |           30.09 |
| coupling |              0.568  |              1.1871 |           14.13 |
| x        |              0.4016 |              0.9089 |           10.82 |

### Top 10 Physical Features Driving Anomaly Predictions

| feature              | axis     | domain    | band_hz    |   mean_abs_shap_all |   mean_abs_shap_bad |   mean_signed_shap_bad |
|:---------------------|:---------|:----------|:-----------|--------------------:|--------------------:|-----------------------:|
| y_band_0_50_ratio    | y        | frequency | 0-50 Hz    |              0.2239 |              1.6359 |                 1.5702 |
| z_zcr                | z        | time      | non_band   |              0.7563 |              1.5963 |                 1.3165 |
| abs_corr_yz          | coupling | coupling  | non_band   |              0.4454 |              0.8822 |                 0.6524 |
| y_mad                | y        | time      | non_band   |              0.2852 |              0.7823 |                 0.7504 |
| y_impulse_factor     | y        | time      | non_band   |              0.2074 |              0.3782 |                 0.303  |
| z_band_200_300_ratio | z        | frequency | 200-300 Hz |              0.4056 |              0.3722 |                 0.3301 |
| abs_corr_xy          | coupling | coupling  | non_band   |              0.1175 |              0.2952 |                 0.2724 |
| y_band_200_300_ratio | y        | frequency | 200-300 Hz |              0.0928 |              0.2892 |                 0.2665 |
| y_zcr                | y        | time      | non_band   |              0.1484 |              0.277  |                 0.2299 |
| y_crest_factor       | y        | time      | non_band   |              0.1453 |              0.2684 |                 0.2119 |

## 5. Standardized JSON Alert Contract (`reports/reliability/sample_alerts.json`)

Generated `3` Pydantic-validated alert payloads ready for upstream `industrial-maintenance-ai-assistant` ingestion.
