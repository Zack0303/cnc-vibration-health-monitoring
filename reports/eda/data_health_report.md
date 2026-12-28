# Bosch CNC Machining Dataset — Data Health & EDA Report

## 1. Executive Summary

- **Total `.h5` files**: `1702` (`good`: `1632`, `bad`: `70`, anomaly rate: `4.11%`)
- **Total raw size**: `908.12 MB`
- **Sampling rate**: `2000 Hz` (3 channels: X, Y, Z)
- **Array dtypes**: `{'float64': 810, 'int64': 765, 'float32': 127}`

## 2. Data Integrity & Anomaly Checks

| Check | Count | Status |
|---|---:|---|
| `read_failures` | 0 | PASS |
| `filename_parse_failures` | 0 | PASS |
| `path_filename_mismatches` | 0 | PASS |
| `files_with_nan` | 0 | PASS |
| `files_with_inf` | 0 | PASS |
| `files_with_zero_length` | 0 | PASS |
| `files_with_zero_var_axis` | 0 | PASS |
| `files_with_extreme_spikes` | 1691 | INFO |
| `duplicate_sample_ids` | 0 | PASS |

## 3. Signal Length & Duration Distribution

| Quantile | Samples | Duration (sec) |
|---|---:|---:|
| p00 | 26,793 | 13.396 |
| p05 | 43,008 | 21.504 |
| p25 | 62,747 | 31.373 |
| p50 | 87,040 | 43.520 |
| p75 | 130,048 | 65.024 |
| p95 | 220,108 | 110.054 |
| p100 | 317,440 | 158.720 |

## 4. Distribution by Machine

| machine_id   |   total |   bad |   good | bad_rate   |
|:-------------|--------:|------:|-------:|:-----------|
| M01          |     519 |    34 |    485 | 6.55%      |
| M02          |     644 |    27 |    617 | 4.19%      |
| M03          |     539 |     9 |    530 | 1.67%      |

## 5. Distribution by Timeframe (Chronological)

| timeframe   | timeframe_label   |   total |   bad |   good | bad_rate   |
|:------------|:------------------|--------:|------:|-------:|:-----------|
| 2019-02     | Feb_2019          |     124 |    39 |     85 | 31.45%     |
| 2019-08     | Aug_2019          |     738 |    14 |    724 | 1.90%      |
| 2020-02     | Feb_2020          |     272 |     0 |    272 | 0.00%      |
| 2020-08     | Aug_2020          |      99 |     0 |     99 | 0.00%      |
| 2021-02     | Feb_2021          |     349 |     8 |    341 | 2.29%      |
| 2021-08     | Aug_2021          |     120 |     9 |    111 | 7.50%      |

## 6. Machine × Timeframe Coverage (`total (bad)`)

| timeframe   | M01         | M02         | M03         |
|:------------|:------------|:------------|:------------|
| 2019-02     | 78 (19 bad) | 46 (20 bad) | 0 (0 bad)   |
| 2019-08     | 198 (7 bad) | 273 (4 bad) | 267 (3 bad) |
| 2020-02     | 58 (0 bad)  | 85 (0 bad)  | 129 (0 bad) |
| 2020-08     | 0 (0 bad)   | 62 (0 bad)  | 37 (0 bad)  |
| 2021-02     | 154 (2 bad) | 133 (2 bad) | 62 (4 bad)  |
| 2021-08     | 31 (6 bad)  | 45 (1 bad)  | 44 (2 bad)  |

## 7. Distribution by Operation (with Signal Duration)

| operation_id   |   total |   good |   bad | bad_rate   |   med_dur_sec |   min_dur_sec |   max_dur_sec |
|:---------------|--------:|-------:|------:|:-----------|--------------:|--------------:|--------------:|
| OP00           |      84 |     83 |     1 | 1.19%      |        134.14 |        130    |        158.72 |
| OP01           |     143 |    136 |     7 | 4.90%      |         29.18 |         17.45 |         33.28 |
| OP02           |     152 |    148 |     4 | 2.63%      |         44.03 |         35.86 |         49.15 |
| OP03           |      70 |     68 |     2 | 2.86%      |         79.87 |         69.83 |         89.6  |
| OP04           |     112 |    105 |     7 | 6.25%      |         66.84 |         33.87 |         72.19 |
| OP05           |     120 |    114 |     6 | 5.00%      |         20.99 |         13.4  |         24.62 |
| OP06           |      88 |     84 |     4 | 4.55%      |         93.39 |         74.75 |         96.26 |
| OP07           |     158 |    148 |    10 | 6.33%      |         24.58 |         14.74 |         27.14 |
| OP08           |     119 |    112 |     7 | 5.88%      |         37.89 |         29.59 |         41.47 |
| OP09           |     114 |    113 |     1 | 0.88%      |        104.99 |         96.95 |        110.08 |
| OP10           |     119 |    112 |     7 | 5.88%      |         48.13 |         40    |         51.2  |
| OP11           |      74 |     68 |     6 | 8.11%      |         58.88 |         45    |         60.93 |
| OP12           |     123 |    118 |     5 | 4.07%      |         48.13 |         42.41 |         54.78 |
| OP13           |     142 |    142 |     0 | 0.00%      |         33.28 |         31.23 |         35.33 |
| OP14           |      84 |     81 |     3 | 3.57%      |         33.28 |         26.31 |         36.35 |

## 8. Operation × Machine Coverage (`total (bad)`)

| operation_id   | M01        | M02        | M03        |
|:---------------|:-----------|:-----------|:-----------|
| OP00           | 29 (0 bad) | 27 (1 bad) | 28 (0 bad) |
| OP01           | 40 (2 bad) | 54 (3 bad) | 49 (2 bad) |
| OP02           | 46 (1 bad) | 54 (2 bad) | 52 (1 bad) |
| OP03           | 28 (1 bad) | 29 (1 bad) | 13 (0 bad) |
| OP04           | 36 (2 bad) | 32 (3 bad) | 44 (2 bad) |
| OP05           | 38 (4 bad) | 44 (2 bad) | 38 (0 bad) |
| OP06           | 23 (4 bad) | 30 (0 bad) | 35 (0 bad) |
| OP07           | 47 (4 bad) | 55 (3 bad) | 56 (3 bad) |
| OP08           | 34 (3 bad) | 46 (4 bad) | 39 (0 bad) |
| OP09           | 36 (1 bad) | 43 (0 bad) | 35 (0 bad) |
| OP10           | 33 (4 bad) | 46 (2 bad) | 40 (1 bad) |
| OP11           | 21 (4 bad) | 33 (2 bad) | 20 (0 bad) |
| OP12           | 37 (3 bad) | 44 (2 bad) | 42 (0 bad) |
| OP13           | 43 (0 bad) | 51 (0 bad) | 48 (0 bad) |
| OP14           | 28 (1 bad) | 56 (2 bad) | 0 (0 bad)  |

## 9. Median Tri-Axial Signal Statistics (`good` vs `bad`)

| label   |   x_rms |   y_rms |   z_rms |   x_kurtosis |   y_kurtosis |   z_kurtosis |   max_abs_value |
|:--------|--------:|--------:|--------:|-------------:|-------------:|-------------:|----------------:|
| bad     | 431.796 | 261.096 | 1065.65 |        5.051 |        0.639 |        0.505 |            2310 |
| good    | 398.196 | 180.702 | 1043.6  |        6.355 |        4.708 |        2.04  |            2332 |
