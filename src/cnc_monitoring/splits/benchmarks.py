"""Deterministic, file-level leakage-free benchmark splitters."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

DEFAULT_SEED: int = 42
DEFAULT_CAL_FRACTION: float = 0.20


class BenchmarkName(StrEnum):
    """Supported evaluation split protocols."""

    RANDOM_STRATIFIED = "random_stratified"
    TEMPORAL_DRIFT = "temporal_drift"
    LOMO = "lomo"
    GROUP_OPERATION = "group_operation"


class SplitRole(StrEnum):
    """Disjoint sample role inside a single fold."""

    TRAIN = "train"
    CAL = "cal"
    TEST = "test"


def _carve_calibration(
    non_test_df: pd.DataFrame,
    cal_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split non-test indices into stratified (train, cal) subsets at file level."""
    y = non_test_df["target"].to_numpy()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=cal_fraction, random_state=seed)
    train_pos, cal_pos = next(splitter.split(non_test_df, y))
    return non_test_df.index.to_numpy()[train_pos], non_test_df.index.to_numpy()[cal_pos]


def _make_fold_frame(
    manifest: pd.DataFrame,
    benchmark: BenchmarkName,
    fold_id: str,
    train_idx: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
) -> pd.DataFrame:
    """Assemble standardized long-format split assignments for one fold."""
    roles = pd.Series(index=manifest.index, dtype="object")
    roles.loc[train_idx] = SplitRole.TRAIN.value
    roles.loc[cal_idx] = SplitRole.CAL.value
    roles.loc[test_idx] = SplitRole.TEST.value

    if roles.isna().any():
        missing = int(roles.isna().sum())
        raise ValueError(f"{benchmark.value}/{fold_id}: {missing} samples missing role assignment")

    return pd.DataFrame(
        {
            "benchmark": benchmark.value,
            "fold_id": fold_id,
            "sample_id": manifest["sample_id"].to_numpy(),
            "role": roles.to_numpy(),
        }
    )


def build_random_stratified(
    manifest: pd.DataFrame,
    n_splits: int = 5,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Benchmark A: 5-Fold StratifiedKFold (laboratory illusion baseline)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    frames: list[pd.DataFrame] = []
    for k, (non_test_pos, test_pos) in enumerate(skf.split(manifest, manifest["target"])):
        non_test_df = manifest.iloc[non_test_pos]
        test_idx = manifest.index.to_numpy()[test_pos]
        train_idx, cal_idx = _carve_calibration(non_test_df, cal_fraction, seed=seed + k)
        frames.append(
            _make_fold_frame(
                manifest,
                BenchmarkName.RANDOM_STRATIFIED,
                f"fold_{k}",
                train_idx,
                cal_idx,
                test_idx,
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_temporal_drift(
    manifest: pd.DataFrame,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Benchmark B: Chronological forward-in-time splits (no future leakage)."""
    specs = [
        ("2019_to_2020_2021", {"2019-02", "2019-08"}, {"2020-02", "2020-08", "2021-02", "2021-08"}),
        ("2019_2020_to_2021", {"2019-02", "2019-08", "2020-02", "2020-08"}, {"2021-02", "2021-08"}),
    ]
    frames: list[pd.DataFrame] = []
    for k, (fold_id, train_tfs, test_tfs) in enumerate(specs):
        non_test_df = manifest[manifest["timeframe"].isin(train_tfs)]
        test_df = manifest[manifest["timeframe"].isin(test_tfs)]
        train_idx, cal_idx = _carve_calibration(non_test_df, cal_fraction, seed=seed + 100 + k)
        frames.append(
            _make_fold_frame(
                manifest,
                BenchmarkName.TEMPORAL_DRIFT,
                fold_id,
                train_idx,
                cal_idx,
                test_df.index.to_numpy(),
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_lomo(
    manifest: pd.DataFrame,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Benchmark C: Leave-One-Machine-Out (M01 / M02 / M03)."""
    machines = sorted(manifest["machine_id"].unique())
    frames: list[pd.DataFrame] = []
    for k, held_out_machine in enumerate(machines):
        non_test_df = manifest[manifest["machine_id"] != held_out_machine]
        test_df = manifest[manifest["machine_id"] == held_out_machine]
        train_idx, cal_idx = _carve_calibration(non_test_df, cal_fraction, seed=seed + 200 + k)
        frames.append(
            _make_fold_frame(
                manifest,
                BenchmarkName.LOMO,
                f"test_{held_out_machine}",
                train_idx,
                cal_idx,
                test_df.index.to_numpy(),
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_group_operation(
    manifest: pd.DataFrame,
    n_splits: int = 5,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Benchmark D: 5-Fold StratifiedGroupKFold grouped by operation_id."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    frames: list[pd.DataFrame] = []
    for k, (non_test_pos, test_pos) in enumerate(
        sgkf.split(manifest, manifest["target"], groups=manifest["operation_id"])
    ):
        non_test_df = manifest.iloc[non_test_pos]
        test_idx = manifest.index.to_numpy()[test_pos]
        train_idx, cal_idx = _carve_calibration(non_test_df, cal_fraction, seed=seed + 300 + k)
        frames.append(
            _make_fold_frame(
                manifest,
                BenchmarkName.GROUP_OPERATION,
                f"fold_{k}",
                train_idx,
                cal_idx,
                test_idx,
            )
        )
    return pd.concat(frames, ignore_index=True)


def validate_splits(manifest: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Assert zero sample leakage and strict domain/temporal isolation invariants."""
    expected_ids = set(manifest["sample_id"])
    meta = manifest.set_index("sample_id")

    for (benchmark, fold_id), group in splits.groupby(["benchmark", "fold_id"]):
        # 1. Exact file coverage and zero duplicate assignments
        if group["sample_id"].duplicated().any():
            raise AssertionError(f"{benchmark}/{fold_id}: duplicate sample_id found")
        if set(group["sample_id"]) != expected_ids:
            raise AssertionError(f"{benchmark}/{fold_id}: sample_id set mismatch with manifest")

        by_role = {
            role: set(group.loc[group["role"] == role, "sample_id"])
            for role in (SplitRole.TRAIN.value, SplitRole.CAL.value, SplitRole.TEST.value)
        }
        # 2. Pairwise disjointness
        if by_role["train"] & by_role["cal"]:
            raise AssertionError(f"{benchmark}/{fold_id}: train/cal overlap")
        if by_role["train"] & by_role["test"]:
            raise AssertionError(f"{benchmark}/{fold_id}: train/test overlap")
        if by_role["cal"] & by_role["test"]:
            raise AssertionError(f"{benchmark}/{fold_id}: cal/test overlap")

        # 3. Positive class presence in train, cal, and test
        for role, ids in by_role.items():
            pos = int(meta.loc[list(ids), "target"].sum())
            if pos == 0:
                raise AssertionError(f"{benchmark}/{fold_id}: role '{role}' has 0 positive samples")

        non_test_ids = list(by_role["train"] | by_role["cal"])
        test_ids = list(by_role["test"])

        # 4. Benchmark-specific domain/time isolation invariants
        if benchmark == BenchmarkName.TEMPORAL_DRIFT.value:
            max_train_tf = str(meta.loc[non_test_ids, "timeframe"].max())
            min_test_tf = str(meta.loc[test_ids, "timeframe"].min())
            if max_train_tf >= min_test_tf:
                raise AssertionError(
                    f"{benchmark}/{fold_id}: temporal leakage ({max_train_tf} >= {min_test_tf})"
                )
        elif benchmark == BenchmarkName.LOMO.value:
            overlap = set(meta.loc[non_test_ids, "machine_id"]) & set(
                meta.loc[test_ids, "machine_id"]
            )
            if overlap:
                raise AssertionError(f"{benchmark}/{fold_id}: machine leakage {overlap}")
        elif benchmark == BenchmarkName.GROUP_OPERATION.value:
            overlap = set(meta.loc[non_test_ids, "operation_id"]) & set(
                meta.loc[test_ids, "operation_id"]
            )
            if overlap:
                raise AssertionError(f"{benchmark}/{fold_id}: operation leakage {overlap}")


def build_all_benchmarks(
    manifest: pd.DataFrame,
    cal_fraction: float = DEFAULT_CAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Build and validate all four leakage-free benchmark split tables."""
    all_splits = pd.concat(
        [
            build_random_stratified(manifest, n_splits=5, cal_fraction=cal_fraction, seed=seed),
            build_temporal_drift(manifest, cal_fraction=cal_fraction, seed=seed),
            build_lomo(manifest, cal_fraction=cal_fraction, seed=seed),
            build_group_operation(manifest, n_splits=5, cal_fraction=cal_fraction, seed=seed),
        ],
        ignore_index=True,
    )
    validate_splits(manifest, all_splits)
    return all_splits
