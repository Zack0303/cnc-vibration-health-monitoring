"""Unit tests for Step 4 conformal guarantees, sensor stress helpers, and JSON alert contract."""

import json

import numpy as np

from cnc_monitoring.reliability.alert_schema import (
    AlertSeverity,
    ConformalDecision,
    FeatureDriver,
    MaintenanceAlertPayload,
)
from cnc_monitoring.reliability.conformal import (
    ClassConditionalConformal,
    ConformalAnomalyDetector,
)
from cnc_monitoring.reliability.stress_test import drop_axis, inject_gaussian_noise
from cnc_monitoring.reliability.xai import parse_feature_physics


def test_class_conditional_conformal_coverage_iid() -> None:
    rng = np.random.default_rng(42)
    cal_scores = np.concatenate([rng.normal(0.2, 0.1, 200), rng.normal(0.8, 0.1, 40)])
    cal_y = np.array([0] * 200 + [1] * 40)
    test_scores = np.concatenate([rng.normal(0.2, 0.1, 400), rng.normal(0.8, 0.1, 60)])
    test_y = np.array([0] * 400 + [1] * 60)

    cp = ClassConditionalConformal(alpha=0.10).fit(cal_scores, cal_y)
    m = cp.evaluate(test_scores, test_y)
    assert m.empirical_coverage >= 0.85
    assert m.auto_bad_fpr <= 0.12
    assert m.safety_catch_rate >= 0.90


def test_cad_controls_fpr_under_iid() -> None:
    rng = np.random.default_rng(7)
    cal_good = rng.normal(0.0, 1.0, 300)
    test_good = rng.normal(0.0, 1.0, 500)
    cad = ConformalAnomalyDetector(alpha=0.05).fit(cal_good)
    fpr = float(np.mean(cad.predict_anomaly(test_good)))
    assert fpr <= 0.08


def test_sensor_stress_helpers() -> None:
    rng = np.random.default_rng(1)
    sig = rng.normal(0.0, 100.0, size=(4000, 3)).astype(np.float32)
    noisy = inject_gaussian_noise(sig, snr_db=0.0, rng=rng)
    assert noisy.shape == sig.shape
    assert np.std(noisy - sig) > 50.0

    dropped = drop_axis(sig, 1)
    assert np.all(dropped[:, 1] == 0.0)
    assert np.allclose(dropped[:, 0], sig[:, 0])


def test_parse_feature_physics_and_alert_schema_roundtrip() -> None:
    assert parse_feature_physics("y_band_200_300_ratio") == ("y", "frequency", "200-300 Hz")
    assert parse_feature_physics("z_kurtosis") == ("z", "time", None)
    assert parse_feature_physics("abs_corr_xy") == ("coupling", "coupling", None)

    payload = MaintenanceAlertPayload(
        sample_id="M01_OP07_bad_M01_Aug_2021_OP07_001",
        machine_id="M01",
        operation_id="OP07",
        timeframe="2021-08",
        model_name="sup_lgbm",
        anomaly_score=0.94,
        conformal_alpha=0.10,
        p_value_good=0.01,
        p_value_bad=0.72,
        conformal_decision=ConformalDecision.BAD,
        severity=AlertSeverity.CRITICAL,
        requires_human_review=False,
        dominant_axis="y",
        dominant_frequency_band_hz="200-300 Hz",
        top_drivers=[
            FeatureDriver(
                feature="y_band_200_300_ratio",
                axis="y",
                domain="frequency",
                band_hz="200-300 Hz",
                feature_value=0.267,
                shap_value=1.82,
            )
        ],
        recommended_action="Inspect spindle/tooling along Y-axis in 200-300 Hz.",
    )
    restored = MaintenanceAlertPayload.model_validate(json.loads(payload.model_dump_json()))
    assert restored == payload
