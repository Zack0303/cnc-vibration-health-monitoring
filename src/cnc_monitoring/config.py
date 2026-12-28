"""Centralized paths and acquisition constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "CNC_Machining" / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = PROCESSED_DATA_DIR / "splits"
PREDICTIONS_DIR = PROCESSED_DATA_DIR / "predictions"
FEATURES_PATH = PROCESSED_DATA_DIR / "features.parquet"
WINDOWS_PATH = PROCESSED_DATA_DIR / "windows_2048x6.npz"
REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_REPORT_DIR = REPORTS_DIR / "eda"
SPLITS_REPORT_DIR = REPORTS_DIR / "splits"
MODELS_REPORT_DIR = REPORTS_DIR / "models"
RELIABILITY_REPORT_DIR = REPORTS_DIR / "reliability"

SAMPLING_RATE_HZ: int = 2000
H5_DATASET_KEY: str = "vibration_data"
AXIS_NAMES: tuple[str, str, str] = ("x", "y", "z")
EXPECTED_CHANNELS: int = 3

VALID_MACHINES: tuple[str, ...] = ("M01", "M02", "M03")
VALID_OPERATIONS: tuple[str, ...] = tuple(f"OP{i:02d}" for i in range(15))
VALID_LABELS: tuple[str, str] = ("good", "bad")

MONTH_TO_INT: dict[str, int] = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
