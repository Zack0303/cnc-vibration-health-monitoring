"""Sensor degradation stress testing: Gaussian noise (SNR sweep) & single-axis dropout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cnc_monitoring.config import RAW_DATA_DIR
from cnc_monitoring.data.loader import load_vibration_array
from cnc_monitoring.features.vibration import extract_file_features, extract_file_windows
from cnc_monitoring.models.deep import Supervised1DCNN
from cnc_monitoring.models.tabular import SupervisedLGBM
from cnc_monitoring.splits.benchmarks import SplitRole

SNR_DB_LEVELS: tuple[float | None, ...] = (None, 20.0, 10.0, 5.0, 0.0)
DROPOUT_AXES: tuple[tuple[str, int], ...] = (("drop_X", 0), ("drop_Y", 1), ("drop_Z", 2))


def inject_gaussian_noise(raw: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add per-axis zero-mean Gaussian noise calibrated to AC signal power at target SNR (dB)."""
    arr = np.asarray(raw, dtype=np.float32).copy()
    ac = arr - np.mean(arr, axis=0, keepdims=True)
    sig_power = np.mean(ac**2, axis=0, keepdims=True)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise_std = np.sqrt(np.maximum(noise_power, 1e-12))
    noise = rng.normal(0.0, 1.0, size=arr.shape).astype(np.float32) * noise_std.astype(np.float32)
    return arr + noise


def drop_axis(raw: np.ndarray, axis_idx: int) -> np.ndarray:
    """Simulate complete hardware dropout (flatline zero) on a single accelerometer axis."""
    arr = np.asarray(raw, dtype=np.float32).copy()
    arr[:, axis_idx] = 0.0
    return arr


def run_sensor_stress_tests(
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    feat_df: pd.DataFrame,
    windows_arr: np.ndarray,
    win_sample_ids: np.ndarray,
    raw_data_dir: Path = RAW_DATA_DIR,
    benchmark: str = "temporal_drift",
    fold_id: str = "2019_to_2020_2021",
    seed: int = 42,
) -> pd.DataFrame:
    """Train sup_lgbm and sup_1dcnn cleanly on train fold, stress-test on corrupted test fold."""
    fold = splits[(splits["benchmark"] == benchmark) & (splits["fold_id"] == fold_id)]
    tr_ids = fold.loc[fold["role"] == SplitRole.TRAIN.value, "sample_id"].to_numpy()
    te_ids = fold.loc[fold["role"] == SplitRole.TEST.value, "sample_id"].to_numpy()

    meta = manifest.set_index("sample_id")
    feat_cols = [c for c in feat_df.columns if c != "sample_id"]
    feat_idx = feat_df.set_index("sample_id")
    win_pos = {sid: i for i, sid in enumerate(win_sample_ids)}

    y_tr = meta.loc[tr_ids, "target"].to_numpy()
    y_te = meta.loc[te_ids, "target"].to_numpy()

    # Fit clean models strictly on train fold
    lgbm = SupervisedLGBM(seed=seed).fit(
        feat_idx.loc[tr_ids, feat_cols].to_numpy(dtype=np.float64), y_tr
    )
    cnn = Supervised1DCNN(seed=seed).fit(
        windows_arr[[win_pos[s] for s in tr_ids]], y_tr
    )

    # Load test raw signals once into memory for fast corruption sweeps
    raw_test_signals = [
        load_vibration_array(raw_data_dir / meta.loc[sid, "relative_path"]).astype(np.float32)
        for sid in te_ids
    ]

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    # 1. Clean + SNR noise sweep
    for snr_db in SNR_DB_LEVELS:
        scenario = "clean" if snr_db is None else f"snr_{int(snr_db)}dB"
        corrupted = (
            raw_test_signals
            if snr_db is None
            else [inject_gaussian_noise(sig, snr_db, rng) for sig in raw_test_signals]
        )
        _score_corrupted_set(
            "noise_snr", scenario, corrupted, feat_cols, y_te, lgbm, cnn, rows
        )

    # 2. Single-axis hardware dropout
    for label, axis_idx in DROPOUT_AXES:
        corrupted = [drop_axis(sig, axis_idx) for sig in raw_test_signals]
        _score_corrupted_set(
            "axis_dropout", label, corrupted, feat_cols, y_te, lgbm, cnn, rows
        )

    return pd.DataFrame(rows)


def _score_corrupted_set(
    stress_type: str,
    scenario: str,
    corrupted_signals: list[np.ndarray],
    feat_cols: list[str],
    y_te: np.ndarray,
    lgbm: SupervisedLGBM,
    cnn: Supervised1DCNN,
    rows: list[dict[str, Any]],
) -> None:
    x_rows = [extract_file_features(sig) for sig in corrupted_signals]
    x_mat = pd.DataFrame(x_rows)[feat_cols].to_numpy(dtype=np.float64)
    w_mat = np.stack([extract_file_windows(sig) for sig in corrupted_signals], axis=0)

    for model_name, scores in [("sup_lgbm", lgbm.score(x_mat)), ("sup_1dcnn", cnn.score(w_mat))]:
        rows.append(
            {
                "stress_type": stress_type,
                "scenario": scenario,
                "model": model_name,
                "pr_auc": round(float(average_precision_score(y_te, scores)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
            }
        )
