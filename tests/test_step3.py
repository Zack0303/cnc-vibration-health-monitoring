"""Unit tests for Step 3 feature invariants and dual-paradigm model contracts."""

import numpy as np

from cnc_monitoring.features.vibration import extract_file_features, extract_file_windows
from cnc_monitoring.models.deep import OneClass1DAE, Supervised1DCNN
from cnc_monitoring.models.tabular import (
    OneClassIForest,
    OneClassMahalanobis,
    SupervisedLGBM,
    SupervisedLogReg,
)


def test_features_are_dc_invariant_and_finite() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 150.0, size=(8192, 3))
    shifted = base + np.array([500.0, -300.0, -1024.0])

    f1 = extract_file_features(base)
    f2 = extract_file_features(shifted)

    assert len(f1) == 64
    for key in f1:
        assert np.isfinite(f1[key])
        assert np.isclose(f1[key], f2[key], rtol=1e-4, atol=1e-5), f"DC leak in {key}"


def test_windows_are_dc_removed_and_fixed_shape() -> None:
    rng = np.random.default_rng(11)
    raw = rng.normal(0.0, 100.0, size=(20000, 3)) + np.array([0.0, 20.0, -1020.0])
    wins = extract_file_windows(raw, window_len=2048, n_windows=6)
    assert wins.shape == (6, 3, 2048)
    assert wins.dtype == np.float32
    assert np.max(np.abs(np.mean(wins, axis=-1))) < 1e-3


def test_tabular_models_smoke() -> None:
    rng = np.random.default_rng(42)
    x_good = rng.normal(0.0, 1.0, size=(80, 12))
    x_bad = rng.normal(2.5, 1.2, size=(12, 12))
    x = np.vstack([x_good, x_bad])
    y = np.array([0] * 80 + [1] * 12)

    for model in [
        SupervisedLogReg(seed=42),
        SupervisedLGBM(seed=42),
        OneClassMahalanobis(),
        OneClassIForest(seed=42),
    ]:
        model.fit(x, y)
        scores = model.score(x)
        assert scores.shape == (len(y),)
        assert np.all(np.isfinite(scores))
        assert float(np.mean(scores[y == 1])) > float(np.mean(scores[y == 0]))


def test_deep_models_smoke() -> None:
    rng = np.random.default_rng(42)
    w_good = rng.normal(0.0, 1.0, size=(16, 2, 3, 2048)).astype(np.float32)
    w_bad = rng.normal(0.0, 3.5, size=(4, 2, 3, 2048)).astype(np.float32)
    w = np.concatenate([w_good, w_bad], axis=0)
    y = np.array([0] * 16 + [1] * 4)

    for model in [
        Supervised1DCNN(epochs=2, batch_size=8, seed=42),
        OneClass1DAE(epochs=2, batch_size=8, seed=42),
    ]:
        model.fit(w, y)
        scores = model.score(w)
        assert scores.shape == (len(y),)
        assert np.all(np.isfinite(scores))
