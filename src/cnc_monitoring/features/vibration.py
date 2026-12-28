"""DC-free, duration-invariant tri-axial vibration features and fixed-length windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from cnc_monitoring.config import (
    AXIS_NAMES,
    FEATURES_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLING_RATE_HZ,
    WINDOWS_PATH,
)
from cnc_monitoring.data.loader import load_vibration_array

EPS = 1e-12
WELCH_NPERSEG = 2048
WINDOW_LENGTH = 2048  # 1.024s at 2000 Hz
WINDOWS_PER_FILE = 6

# 8 physically meaningful frequency sub-bands spanning 0..1000 Hz (Nyquist)
BAND_EDGES_HZ: tuple[tuple[int, int], ...] = (
    (0, 50),
    (50, 100),
    (100, 200),
    (200, 300),
    (300, 450),
    (450, 600),
    (600, 800),
    (800, 1000),
)


def preprocess_signal(raw: np.ndarray) -> np.ndarray:
    """Enforce Step 2 anti-shortcut rules: cast to float32 and remove per-axis DC offset."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (n_samples, 3) array, got {arr.shape}")
    return arr - np.mean(arr, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)


def extract_file_features(raw: np.ndarray, fs: int = SAMPLING_RATE_HZ) -> dict[str, float]:
    """Extract 63 DC-free, duration-invariant tri-axial time + frequency + coupling features."""
    ac = preprocess_signal(raw).astype(np.float64, copy=False)
    feats: dict[str, float] = {}
    rms_vals: list[float] = []

    for idx, ax in enumerate(AXIS_NAMES):
        sig = ac[:, idx]
        abs_sig = np.abs(sig)
        rms = float(np.sqrt(np.mean(sig**2)))
        rms_vals.append(rms)

        mean_abs = float(np.mean(abs_sig))
        peak = float(np.max(abs_sig))
        mad = float(np.median(np.abs(sig - np.median(sig))) * 1.4826)
        zcr = float(np.mean(sig[:-1] * sig[1:] < 0)) if len(sig) > 1 else 0.0

        # Time-domain features (7 per axis)
        feats[f"{ax}_rms"] = rms
        feats[f"{ax}_mad"] = mad
        feats[f"{ax}_kurtosis"] = float(kurtosis(sig, fisher=True)) if rms > EPS else 0.0
        feats[f"{ax}_skew"] = float(skew(sig)) if rms > EPS else 0.0
        feats[f"{ax}_crest_factor"] = peak / (rms + EPS)
        feats[f"{ax}_impulse_factor"] = peak / (mean_abs + EPS)
        feats[f"{ax}_zcr"] = zcr

        # Frequency-domain features via Welch PSD (12 per axis)
        nperseg = min(WELCH_NPERSEG, len(sig))
        freqs, pxx = welch(sig, fs=fs, nperseg=nperseg)
        total_power = float(np.trapezoid(pxx, freqs))
        feats[f"{ax}_log_total_power"] = float(np.log1p(max(total_power, 0.0)))

        if total_power > EPS:
            for lo, hi in BAND_EDGES_HZ:
                if hi == BAND_EDGES_HZ[-1][1]:
                    mask = (freqs >= lo) & (freqs <= hi)
                else:
                    mask = (freqs >= lo) & (freqs < hi)
                band_power = float(np.trapezoid(pxx[mask], freqs[mask])) if np.any(mask) else 0.0
                feats[f"{ax}_band_{lo}_{hi}_ratio"] = band_power / total_power

            p_norm = pxx / (np.sum(pxx) + EPS)
            feats[f"{ax}_spectral_centroid"] = float(np.sum(freqs * p_norm))
            feats[f"{ax}_peak_freq"] = float(freqs[int(np.argmax(pxx))])
            entropy = -float(np.sum(p_norm * np.log(p_norm + EPS)))
            feats[f"{ax}_spectral_entropy"] = entropy / float(np.log(len(pxx) + EPS))
        else:
            for lo, hi in BAND_EDGES_HZ:
                feats[f"{ax}_band_{lo}_{hi}_ratio"] = 0.0
            feats[f"{ax}_spectral_centroid"] = 0.0
            feats[f"{ax}_peak_freq"] = 0.0
            feats[f"{ax}_spectral_entropy"] = 0.0

    # Cross-axis coupling features (6 total)
    vec_rms = float(np.sqrt(sum(v**2 for v in rms_vals)))
    feats["vec_rms"] = vec_rms
    for ax, r_val in zip(AXIS_NAMES, rms_vals, strict=True):
        feats[f"{ax}_energy_share"] = (r_val**2) / (vec_rms**2 + EPS)

    for (i, ax_i), (j, ax_j) in [((0, "x"), (1, "y")), ((0, "x"), (2, "z")), ((1, "y"), (2, "z"))]:
        denom = rms_vals[i] * rms_vals[j]
        corr = float(np.mean(ac[:, i] * ac[:, j]) / (denom + EPS)) if denom > EPS else 0.0
        feats[f"abs_corr_{ax_i}{ax_j}"] = abs(corr)

    return feats


def extract_file_windows(
    raw: np.ndarray,
    window_len: int = WINDOW_LENGTH,
    n_windows: int = WINDOWS_PER_FILE,
) -> np.ndarray:
    """Extract evenly spaced, per-window DC-removed (n_windows, 3, window_len) float32 tensor."""
    arr = np.asarray(raw, dtype=np.float32)
    n_samples = arr.shape[0]
    if n_samples < window_len:
        pad = window_len - n_samples
        arr = np.pad(arr, ((0, pad), (0, 0)), mode="reflect")
        n_samples = arr.shape[0]

    max_start = n_samples - window_len
    starts = np.linspace(0, max_start, num=n_windows, dtype=int)
    windows = np.empty((n_windows, 3, window_len), dtype=np.float32)
    for k, s in enumerate(starts):
        seg = arr[s : s + window_len, :]
        seg = seg - np.mean(seg, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        windows[k] = seg.T
    return windows


def run_feature_pipeline(
    manifest_path: Path = PROCESSED_DATA_DIR / "manifest.parquet",
    raw_data_dir: Path = RAW_DATA_DIR,
    features_path: Path = FEATURES_PATH,
    windows_path: Path = WINDOWS_PATH,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract and cache tabular vibration features + fixed-length waveform windows."""
    manifest = pd.read_parquet(manifest_path)
    feat_rows: list[dict[str, float | str]] = []
    sample_ids: list[str] = []
    all_windows = np.empty((len(manifest), WINDOWS_PER_FILE, 3, WINDOW_LENGTH), dtype=np.float32)

    for idx, row in enumerate(manifest.itertuples(index=False)):
        fp = raw_data_dir / row.relative_path
        raw = load_vibration_array(fp)
        feats = extract_file_features(raw)
        feats["sample_id"] = row.sample_id
        feat_rows.append(feats)
        sample_ids.append(row.sample_id)
        all_windows[idx] = extract_file_windows(raw)

    feat_df = pd.DataFrame(feat_rows)
    cols = ["sample_id"] + [c for c in feat_df.columns if c != "sample_id"]
    feat_df = feat_df[cols]

    features_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(features_path, index=False)
    np.savez(windows_path, sample_ids=np.array(sample_ids), windows=all_windows)

    return feat_df, all_windows
