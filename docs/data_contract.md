# Data Contract: Bosch CNC Machining Vibration Dataset

## 1. Source & Provenance

- **Upstream Repository**: `https://github.com/boschresearch/CNC_Machining`
- **Sensor**: Bosch CISS tri-axial accelerometer mounted inside brownfield CNC milling machines
- **Sampling Rate**: `2000 Hz` (`2 kHz`)
- **Storage Location**: `data/raw/CNC_Machining/data/` (gitignored)

## 2. Physical Directory Schema

Every raw sample MUST live at:

```text
data/raw/CNC_Machining/data/<machine_id>/<operation_id>/<label>/<filename>.h5
```

- `<machine_id>`: `M01 | M02 | M03`
- `<operation_id>`: `OP00` through `OP14` (15 distinct machining operations)
- `<label>`: `good` (normal, `y = 0`) or `bad` (anomalous, `y = 1`)
- `<filename>`: `<machine_id>_<Mon>_<YYYY>_<operation_id>_<sample_idx>.h5`
  - Example: `M02_Aug_2019_OP03_000.h5`

## 3. HDF5 Payload Contract

Each `.h5` file MUST satisfy:

- **Dataset key**: `vibration_data`
- **Rank**: 2D array of shape `(n_samples, 3)`
- **Channel order**:
  - `0`: X-axis acceleration
  - `1`: Y-axis acceleration
  - `2`: Z-axis acceleration
- **Numeric validity**: finite values only (`NaN = 0`, `Inf = 0`), non-empty (`n_samples > 0`).

## 4. Integrity Invariants Checked During Audit

The audit pipeline (`src/cnc_monitoring/data/audit.py`) verifies and logs:

1. **Path vs. Filename Consistency**: `machine_id` and `operation_id` encoded in the filename match the parent directory path.
2. **Schema Compliance**: `vibration_data` key exists, 2D shape with exactly 3 channels, numeric dtype.
3. **Signal Completeness**: Counts of `NaN`, `Inf`, zero-length arrays, and zero-variance (dead/stuck) axes (`std < 1e-8`).
4. **Amplitude & Outlier Diagnostics**: Per-axis min/max/mean/std/RMS/kurtosis and extreme spike checks (`|x - median| > 10 * MAD` or `|x| > 10000` raw units).
5. **Stratified Coverage**: Full cross-tabulation of sample counts and anomaly rates across `machine_id × operation_id × timeframe`.

## 5. Downstream Manifest Artifact

Running `scripts/run_eda.py` materializes:

- `data/processed/manifest.parquet` — 1 row per `.h5` sample with parsed metadata, signal length, duration, per-axis summary statistics, and quality flags (gitignored).
- `reports/eda/audit_summary.json` — machine-readable summary for automated checks.
- `reports/eda/data_health_report.md` — human-readable EDA & data quality report.
