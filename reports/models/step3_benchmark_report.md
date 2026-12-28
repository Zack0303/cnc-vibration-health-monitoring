# Step 3 — Physics Feature Engineering & Dual-Paradigm 6-Model Benchmark

## 1. Setup Summary

- **Tabular features**: `64` DC-free, duration-invariant tri-axial features (time-domain RMS/MAD/kurtosis/skew/crest/impulse/ZCR + Welch PSD 8 sub-band energy ratios/centroid/peak/entropy + cross-axis coupling).
- **Deep waveform input**: 6 evenly spaced `2048`-sample (`1.024s`) DC-removed windows per file, standardized on `train` fold channel std, aggregated by `sample_id`.
- **Supervised models** (`train` good + bad): `sup_logreg`, `sup_lgbm`, `sup_1dcnn`.
- **One-class models** (`train` good-only): `oc_mahalanobis`, `oc_iforest`, `oc_1dae`.

## 2. Primary Metric: Mean PR-AUC (Average Precision, 4.11% Anomaly Rate)

| benchmark         |   sup_logreg |   sup_lgbm |   sup_1dcnn |   oc_mahalanobis |   oc_iforest |   oc_1dae |
|:------------------|-------------:|-----------:|------------:|-----------------:|-------------:|----------:|
| random_stratified |       0.9493 |     0.9726 |      0.958  |           0.4111 |       0.3827 |    0.259  |
| temporal_drift    |       0.5883 |     0.714  |      0.8419 |           0.4191 |       0.3259 |    0.2941 |
| lomo              |       0.475  |     0.7554 |      0.8295 |           0.3096 |       0.3795 |    0.4112 |
| group_operation   |       0.7705 |     0.8918 |      0.8755 |           0.3497 |       0.4029 |    0.3951 |

## 3. Mean ROC-AUC

| benchmark         |   sup_logreg |   sup_lgbm |   sup_1dcnn |   oc_mahalanobis |   oc_iforest |   oc_1dae |
|:------------------|-------------:|-----------:|------------:|-----------------:|-------------:|----------:|
| random_stratified |       0.9955 |     0.9906 |      0.9778 |           0.8811 |       0.8988 |    0.7884 |
| temporal_drift    |       0.899  |     0.9145 |      0.9211 |           0.9589 |       0.9218 |    0.927  |
| lomo              |       0.9037 |     0.9392 |      0.9281 |           0.806  |       0.8351 |    0.8354 |
| group_operation   |       0.9673 |     0.9742 |      0.955  |           0.8454 |       0.8711 |    0.7823 |

## 4. Operational Point: Recall at Calibrated 5% FPR (`cal_good` 95th percentile)

| benchmark         |   sup_logreg |   sup_lgbm |   sup_1dcnn |   oc_mahalanobis |   oc_iforest |   oc_1dae |
|:------------------|-------------:|-----------:|------------:|-----------------:|-------------:|----------:|
| random_stratified |       0.9714 |     0.9857 |      0.9714 |           0.4572 |       0.5857 |    0.3714 |
| temporal_drift    |       0.8824 |     0.9118 |      0.8824 |           0.7353 |       0.7059 |    0.5882 |
| lomo              |       0.7585 |     0.8769 |      0.9336 |           0.7836 |       0.508  |    0.4909 |
| group_operation   |       0.9514 |     0.9703 |      0.9389 |           0.4553 |       0.6607 |    0.4616 |

## 5. False Alarm Drift Check: Actual Test FPR at Calibrated 5% Threshold

Target is `≤ 0.05`. Values far above `0.05` quantify real-world threshold drift under temporal/machine shift (directly motivating Step 4 Conformal calibration).

| benchmark         |   sup_logreg |   sup_lgbm |   sup_1dcnn |   oc_mahalanobis |   oc_iforest |   oc_1dae |
|:------------------|-------------:|-----------:|------------:|-----------------:|-------------:|----------:|
| random_stratified |       0.0343 |     0.0386 |      0.0453 |           0.057  |       0.0588 |    0.0472 |
| temporal_drift    |       0.2964 |     0.3308 |      0.4605 |           0.0738 |       0.0522 |    0.0464 |
| lomo              |       0.1013 |     0.2039 |      0.3234 |           0.3635 |       0.1617 |    0.1089 |
| group_operation   |       0.0826 |     0.1409 |      0.1714 |           0.1602 |       0.0984 |    0.086  |

## 6. Temporal Drift & LOMO Per-Fold Breakdown

| benchmark      | fold_id           | model          |   pr_auc |   roc_auc |   recall_at_cal_fpr5 |   actual_test_fpr_at_cal5 |
|:---------------|:------------------|:---------------|---------:|----------:|---------------------:|--------------------------:|
| temporal_drift | 2019_to_2020_2021 | sup_logreg     |   0.4872 |    0.8993 |               0.8824 |                    0.4313 |
| temporal_drift | 2019_to_2020_2021 | sup_lgbm       |   0.7432 |    0.9235 |               0.9412 |                    0.3827 |
| temporal_drift | 2019_to_2020_2021 | oc_mahalanobis |   0.4134 |    0.9587 |               0.8824 |                    0.0923 |
| temporal_drift | 2019_to_2020_2021 | oc_iforest     |   0.2607 |    0.9067 |               0.7647 |                    0.0911 |
| temporal_drift | 2019_to_2020_2021 | sup_1dcnn      |   0.8387 |    0.9323 |               0.8824 |                    0.5006 |
| temporal_drift | 2019_to_2020_2021 | oc_1dae        |   0.2633 |    0.9164 |               0.6471 |                    0.0595 |
| temporal_drift | 2019_2020_to_2021 | sup_logreg     |   0.6893 |    0.8986 |               0.8824 |                    0.1615 |
| temporal_drift | 2019_2020_to_2021 | sup_lgbm       |   0.6849 |    0.9055 |               0.8824 |                    0.2788 |
| temporal_drift | 2019_2020_to_2021 | oc_mahalanobis |   0.4248 |    0.9591 |               0.5882 |                    0.0553 |
| temporal_drift | 2019_2020_to_2021 | oc_iforest     |   0.3912 |    0.937  |               0.6471 |                    0.0133 |
| temporal_drift | 2019_2020_to_2021 | sup_1dcnn      |   0.8451 |    0.9099 |               0.8824 |                    0.4204 |
| temporal_drift | 2019_2020_to_2021 | oc_1dae        |   0.3249 |    0.9377 |               0.5294 |                    0.0332 |
| lomo           | test_M01          | sup_logreg     |   0.6059 |    0.9641 |               0.7941 |                    0.0227 |
| lomo           | test_M01          | sup_lgbm       |   0.8991 |    0.979  |               0.8529 |                    0.0247 |
| lomo           | test_M01          | oc_mahalanobis |   0.5089 |    0.9453 |               0.6471 |                    0.0371 |
| lomo           | test_M01          | oc_iforest     |   0.5384 |    0.9554 |               0.2647 |                    0.0144 |
| lomo           | test_M01          | sup_1dcnn      |   0.8351 |    0.9406 |               0.9118 |                    0.1443 |
| lomo           | test_M01          | oc_1dae        |   0.2442 |    0.8006 |               0.1765 |                    0.0144 |
| lomo           | test_M02          | sup_logreg     |   0.433  |    0.9087 |               0.9259 |                    0.2528 |
| lomo           | test_M02          | sup_lgbm       |   0.6859 |    0.9744 |               1      |                    0.3323 |
| lomo           | test_M02          | oc_mahalanobis |   0.3424 |    0.809  |               0.7037 |                    0.295  |
| lomo           | test_M02          | oc_iforest     |   0.4474 |    0.8439 |               0.7037 |                    0.2253 |
| lomo           | test_M02          | sup_1dcnn      |   0.8694 |    0.9648 |               1      |                    0.2788 |
| lomo           | test_M02          | oc_1dae        |   0.5759 |    0.8448 |               0.5185 |                    0.0519 |
| lomo           | test_M03          | sup_logreg     |   0.3862 |    0.8382 |               0.5556 |                    0.0283 |
| lomo           | test_M03          | sup_lgbm       |   0.6812 |    0.8642 |               0.7778 |                    0.2547 |
| lomo           | test_M03          | oc_mahalanobis |   0.0775 |    0.6637 |               1      |                    0.7585 |
| lomo           | test_M03          | oc_iforest     |   0.1527 |    0.7059 |               0.5556 |                    0.2453 |
| lomo           | test_M03          | sup_1dcnn      |   0.7841 |    0.8788 |               0.8889 |                    0.5472 |
| lomo           | test_M03          | oc_1dae        |   0.4136 |    0.8608 |               0.7778 |                    0.2604 |
