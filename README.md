# CNC Vibration Health Monitoring

[![CI](https://github.com/Zack0303/cnc-vibration-health-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/Zack0303/cnc-vibration-health-monitoring/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Leakage-Free Generalization Benchmarks, Conformal Uncertainty Quantification, Sensor Robustness & Explainable Fault Diagnostics on Real-World Bosch CNC Data**

Built on the open-source Bosch Research brownfield CNC milling dataset (`boschresearch/CNC_Machining`: 3 machines `M01–M03` × 15 operations `OP00–OP14` × 6 timeframes across 2018–2021, 2,000 Hz tri-axial acceleration, 1,702 recordings, 4.11% anomaly rate).

Designed as the **edge signal-intelligence layer** that pairs with [`industrial-maintenance-ai-assistant`](https://github.com/Zack0303/industrial-maintenance-ai-assistant): high-frequency vibration models filter 96% nominal noise at millisecond latency and emit calibrated, physically attributed JSON alerts to an upstream LLM maintenance agent.

---

## Key Engineering Findings

### 1. Data Audit & Shortcut / Confounder Exposure
Full file-level audit ([data_health_report.md](reports/eda/data_health_report.md)) and metadata-only negative-control probes ([step2_splits_and_shortcut_report.md](reports/splits/step2_splits_and_shortcut_report.md)) uncovered three major leakage traps hidden in raw HDF5 files:

- **Earth's Gravity DC Offset (`~1g`)**: Across all 1,702 files, the 3D static mean vector norm is tightly locked at `1025.0 ± 8.6 mg` (Z-axis `≈ -1020 mg`).
- **Shortcut Audit (Metadata-Only Logistic Regression, zero access to vibration waveforms; random = `0.50` ROC-AUC)**:

| Benchmark | `dtype` Only | `duration_sec` Only | Static DC Mean (`x/y/z_mean`) | All Shortcuts |
|---|---:|---:|---:|---:|
| `random_stratified` | **0.8397** | 0.6389 | **0.7411** | **0.8354** |
| `temporal_drift` (`2019 → 2020–2021`) | **0.5217** (collapses) | 0.5547 | **0.2568** (inverts!) | **0.5010** |
| `lomo` (Leave-One-Machine-Out) | 0.7865 | 0.6671 | **0.4571** (`M03`: **0.1379**) | 0.8048 |
| `group_operation` (Unseen Operations) | **0.8500** | 0.7326 | 0.7407 | 0.8382 |

> **Engineering Rule Enforced**: All raw signals are cast uniformly to `float32`, strictly DC-removed per axis/window, and represented via duration-invariant features and fixed `2048`-sample (`1.024s`) windows.

![Operation Waveform and Welch PSD Comparison](reports/eda/op_waveform_spectrum_comparison.png)

---

### 2. Dual-Paradigm 6-Model Benchmark Across 4 Leakage-Free Splits
Every split operates strictly at file level (`sample_id`, 0 overlap verified by unit tests) with a 20% stratified calibration fold (`cal`). Full report: [step3_benchmark_report.md](reports/models/step3_benchmark_report.md).

#### Mean PR-AUC (Primary Imbalanced Metric — 4.11% Anomaly Rate)
| Benchmark | `sup_logreg` | `sup_lgbm` | `sup_1dcnn` | `oc_mahalanobis` | `oc_iforest` | `oc_1dae` |
|---|---:|---:|---:|---:|---:|---:|
| `random_stratified` (Lab Illusion) | 0.9493 | **0.9726** | 0.9580 | 0.4111 | 0.3827 | 0.2590 |
| `temporal_drift` (`2019 → 2020–21`) | 0.5883 | 0.7140 | **0.8419** | 0.4191 | 0.3259 | 0.2941 |
| `lomo` (Unseen Machine) | 0.4750 | 0.7554 | **0.8295** | 0.3096 | 0.3795 | 0.4112 |
| `group_operation` (Unseen Ops) | 0.7705 | **0.8918** | 0.8755 | 0.3497 | 0.4029 | 0.3951 |

#### False-Alarm Drift Check (Actual Test FPR when threshold is calibrated to `5%` on `cal_good`)
| Benchmark | `sup_logreg` | `sup_lgbm` | `sup_1dcnn` | `oc_mahalanobis` | `oc_iforest` | `oc_1dae` |
|---|---:|---:|---:|---:|---:|---:|
| `random_stratified` | 3.43% | 3.86% | 4.53% | 5.70% | 5.88% | 4.72% |
| `temporal_drift` | **29.64%** | **33.08%** | **46.05%** | **7.38%** | **5.22%** | **4.64%** |
| `lomo` | 10.13% | 20.39% | 32.34% | 36.35% | 16.17% | 10.89% |
| `group_operation` | 8.26% | 14.09% | 17.14% | 16.02% | 9.84% | 8.60% |

- **Supervised ranking vs. threshold fragility**: `sup_1dcnn` achieves the highest PR-AUC under temporal (`0.842`) and cross-machine (`0.830`) shifts, yet its uncalibrated false-alarm rate explodes to **46.1%** on 2020–2021 data (`sup_lgbm`: **33.1%**).
- **Good-only stability**: One-class models trained exclusively on `good` runs keep temporal FPR near target (`4.6%–7.4%`), and `oc_mahalanobis` achieves the highest temporal ROC-AUC (`0.959`) across all 6 models.

![Step 3 Benchmark Heatmap](reports/models/step3_benchmark_summary.png)

---

### 3. Conformal Uncertainty Quantification, Sensor Stress & Physical XAI
Full report: [step4_reliability_report.md](reports/reliability/step4_reliability_report.md).

#### A. Class-Conditional Split Conformal Abstention (`α = 0.10`) & 30-Run Target Recalibration
- **Zero target data (`GOOD / BAD / ABSTAIN`)**: On `temporal_drift`, Class-Conditional Conformal cuts `sup_lgbm` auto-alarm FPR **5.8× (`33.08% → 5.71%`)** while keeping **`91.18%`** safety catch rate (`BAD + ABSTAIN`); on `lomo`, it cuts `sup_lgbm` FPR **5.6× (`20.39% → 3.66%`)** with **`96.30%`** safety catch rate.
- **30 unlabeled healthy target runs (CAD Recalibration)**: Recalibrating the conformal threshold on just 30 normal target runs reduces `sup_1dcnn` temporal FPR from **`48.12% → 2.30%`** (`82.35%` recall) and `sup_lgbm` LOMO FPR from **`22.66% → 2.18%`** (`79.05%` recall).

#### B. Sensor Degradation Stress Test (Gaussian Noise SNR & Single-Axis Dropout)
- Under clean temporal drift, `sup_1dcnn` (`0.768` PR-AUC) leads `sup_lgbm` (`0.670`).
- Under heavy additive noise (**`0 dB` SNR**), **`sup_1dcnn` collapses -71% (`0.768 → 0.221`)**, whereas **Welch-PSD `sup_lgbm` holds flat at `0.675` PR-AUC**—demonstrating why physics-informed spectral features remain essential in noisy brownfield environments.

![Sensor Degradation Stress Curves](reports/reliability/step4_sensor_stress_curves.png)

#### C. Physical TreeSHAP Attribution & Standardized JSON Alert Contract
- **Axis attribution on true anomalies**: **Y-axis (`44.96%`) + Z-axis (`30.09%`) = `75.05%`**, cross-axis coupling `14.13%`, X-axis `10.82%`.
- **Dominant spectral bands**: `0–50 Hz` and `200–300 Hz` (matching the `~200 Hz` sub-harmonic fault spike observed in raw Welch PSD).
- **Agent Handoff**: Validated Pydantic v2 alert payloads (`GOOD / BAD / ABSTAIN` + conformal p-values + top physical axis/band drivers) are emitted to [sample_alerts.json](reports/reliability/sample_alerts.json).

![Physical TreeSHAP Attribution](reports/reliability/step4_physical_xai.png)

---

## Repository Layout

```text
cnc-vibration-health-monitoring/
├── docs/data_contract.md             # Formal dataset schema & integrity invariants
├── data/                             # Gitignored (raw Bosch repo + cached features/splits/scores)
├── reports/
│   ├── eda/                          # Step 1 data health report & waveform/PSD figure
│   ├── splits/                       # Step 2 leakage-free split tables & shortcut audit report
│   ├── models/                       # Step 3 6-model × 4-benchmark report & heatmap
│   └── reliability/                  # Step 4 Conformal, stress curves, TreeSHAP XAI & JSON alerts
├── scripts/
│   ├── fetch_data.sh                 # Shallow clone of boschresearch/CNC_Machining
│   ├── run_eda.py                    # Step 1 CLI
│   ├── run_splits_and_audit.py       # Step 2 CLI
│   ├── run_step3_benchmark.py        # Step 3 CLI
│   └── run_step4_reliability.py      # Step 4 CLI
├── src/cnc_monitoring/
│   ├── config.py                     # Centralized paths & acquisition constants
│   ├── data/                         # Typed domain models, HDF5 loader & audit engine
│   ├── splits/                       # Deterministic leakage-free splitters & shortcut probes
│   ├── features/                     # DC-free, duration-invariant time/Welch-PSD & windowing
│   ├── models/                       # Supervised (LR/LGBM/1D-CNN) & One-Class (Mahal/IF/1D-AE)
│   └── reliability/                  # Conformal engine, stress tests, TreeSHAP XAI & alert schema
└── tests/                            # 15 unit & leakage-assertion tests
```

---

## Quickstart (Full Reproduction)

```bash
# 1. Install environment (Python 3.12 via uv; macOS requires `brew install libomp` for LightGBM)
uv sync --extra dev

# 2. Download raw Bosch CNC_Machining dataset (~885 MB, gitignored)
./scripts/fetch_data.sh

# 3. Run all 4 stages end-to-end
uv run python scripts/run_eda.py
uv run python scripts/run_splits_and_audit.py
uv run python scripts/run_step3_benchmark.py
uv run python scripts/run_step4_reliability.py

# 4. Run full verification suite
uv run pytest && uv run ruff check src tests scripts
```

---

## Honest Limitations & Next Steps

1. **Scarce Anomaly Count (`n = 70` total `bad`)**: Individual test folds contain `9–34` positive samples (`M03` has 9; 2021 has 17), so single-fold recall has inherent finite-sample variance. All reports explicitly list per-fold `test_bad` counts.
2. **Global vs. Per-Operation One-Class Envelopes**: Current good-only models fit a single global boundary across all 15 operations despite distinct per-operation cutting spectra (`OP00` 495 Hz vs. `OP05` 399 Hz). Conditioning one-class models on PLC operation ID (Per-Operation Normal Envelopes) is the clearest path to raising good-only PR-AUC in production.

---

## Dataset Attribution

> Tnani, Mohamed-Ali; Feil, Michael; Diepold, Klaus. *Smart Data Collection System for Brownfield CNC Milling Machines: A New Benchmark Dataset for Data-Driven Machine Monitoring.* Procedia CIRP 2022, 107, 131–136. DOI: `10.1016/j.procir.2022.04.022` (Dataset licensed under CC-BY-4.0).
