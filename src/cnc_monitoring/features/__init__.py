"""Physics-informed tri-axial vibration feature extraction and windowing."""

from cnc_monitoring.features.vibration import (
    BAND_EDGES_HZ,
    WINDOW_LENGTH,
    WINDOWS_PER_FILE,
    extract_file_features,
    extract_file_windows,
    preprocess_signal,
    run_feature_pipeline,
)

__all__ = [
    "BAND_EDGES_HZ",
    "WINDOW_LENGTH",
    "WINDOWS_PER_FILE",
    "extract_file_features",
    "extract_file_windows",
    "preprocess_signal",
    "run_feature_pipeline",
]
