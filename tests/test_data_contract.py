"""Unit tests for Bosch CNC_Machining data contract and audit pipeline."""

from pathlib import Path

import h5py
import numpy as np

from cnc_monitoring.data.audit import run_dataset_audit
from cnc_monitoring.data.loader import parse_sample_path


def test_parse_sample_path_valid(tmp_path: Path) -> None:
    file_path = tmp_path / "M02" / "OP03" / "bad" / "M02_Aug_2019_OP03_007.h5"
    meta = parse_sample_path(file_path, tmp_path)
    assert meta.machine_id == "M02"
    assert meta.operation_id == "OP03"
    assert meta.label.value == "bad"
    assert meta.target == 1
    assert meta.timeframe == "2019-08"
    assert meta.example_index == 7
    assert meta.path_filename_consistent is True
    assert meta.filename_parse_ok is True


def test_parse_sample_path_mismatch(tmp_path: Path) -> None:
    file_path = tmp_path / "M01" / "OP03" / "good" / "M02_Aug_2019_OP03_000.h5"
    meta = parse_sample_path(file_path, tmp_path)
    assert meta.machine_id == "M01"
    assert meta.path_filename_consistent is False
    assert meta.filename_parse_ok is True


def test_run_dataset_audit_synthetic(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"

    rng = np.random.default_rng(42)
    samples = [
        ("M01", "OP00", "good", "M01_Oct_2018_OP00_000.h5", rng.normal(0, 1.0, size=(4000, 3))),
        ("M01", "OP00", "bad", "M01_Feb_2019_OP00_001.h5", rng.normal(0, 3.0, size=(6000, 3))),
    ]
    for m, op, lbl, fname, arr in samples:
        p = raw_dir / m / op / lbl / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(p, "w") as f:
            f.create_dataset("vibration_data", data=arr)

    df, summary = run_dataset_audit(raw_dir, proc_dir, rep_dir)
    assert len(df) == 2
    assert summary["good_count"] == 1
    assert summary["bad_count"] == 1
    assert summary["quality_checks"]["read_failures"] == 0
    assert (proc_dir / "manifest.parquet").exists()
    assert (rep_dir / "audit_summary.json").exists()
    assert (rep_dir / "data_health_report.md").exists()
