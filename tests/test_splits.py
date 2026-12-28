"""Leakage-assertion unit tests for Step 2 benchmark splitters."""

from pathlib import Path

import pandas as pd
import pytest

from cnc_monitoring.config import PROCESSED_DATA_DIR
from cnc_monitoring.splits.benchmarks import BenchmarkName, build_all_benchmarks, validate_splits
from cnc_monitoring.splits.shortcut_audit import run_shortcut_audit


def _load_real_manifest() -> pd.DataFrame:
    manifest_path = PROCESSED_DATA_DIR / "manifest.parquet"
    if not manifest_path.exists():
        pytest.skip("Real manifest.parquet not generated yet")
    return pd.read_parquet(manifest_path)


def test_real_manifest_all_benchmarks_zero_leakage() -> None:
    manifest = _load_real_manifest()
    splits = build_all_benchmarks(manifest)
    validate_splits(manifest, splits)

    benchmarks = set(splits["benchmark"].unique())
    assert benchmarks == {b.value for b in BenchmarkName}

    # Verify exact fold counts: 5 random + 2 temporal + 3 LOMO + 5 group_op = 15 folds
    fold_pairs = splits[["benchmark", "fold_id"]].drop_duplicates()
    assert len(fold_pairs) == 15


def test_validator_catches_temporal_leakage() -> None:
    manifest = _load_real_manifest()
    splits = build_all_benchmarks(manifest)

    # Corrupt temporal_drift by swapping one 2021 test sample into train
    corrupted = splits.copy()
    mask = (corrupted["benchmark"] == BenchmarkName.TEMPORAL_DRIFT.value) & (
        corrupted["fold_id"] == "2019_to_2020_2021"
    )
    test_rows = corrupted[mask & (corrupted["role"] == "test")]
    corrupted.loc[test_rows.index[0], "role"] = "train"

    with pytest.raises(AssertionError, match="temporal leakage"):
        validate_splits(manifest, corrupted)


def test_validator_catches_machine_leakage() -> None:
    manifest = _load_real_manifest()
    splits = build_all_benchmarks(manifest)

    corrupted = splits.copy()
    mask = (corrupted["benchmark"] == BenchmarkName.LOMO.value) & (
        corrupted["fold_id"] == "test_M01"
    )
    test_rows = corrupted[mask & (corrupted["role"] == "test")]
    corrupted.loc[test_rows.index[0], "role"] = "train"

    with pytest.raises(AssertionError, match="machine leakage"):
        validate_splits(manifest, corrupted)


def test_shortcut_audit_runs_end_to_end(tmp_path: Path) -> None:
    manifest = _load_real_manifest()
    splits = build_all_benchmarks(manifest)
    results = run_shortcut_audit(manifest, splits)
    assert len(results) == 15 * 4  # 15 folds * 4 probes
    assert results["roc_auc"].between(0.0, 1.0).all()
    assert results["pr_auc"].between(0.0, 1.0).all()
