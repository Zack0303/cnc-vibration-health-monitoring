"""Physical TreeSHAP axis & frequency-band XAI plus JSON alert generation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from cnc_monitoring.models.tabular import SupervisedLGBM
from cnc_monitoring.reliability.alert_schema import (
    ConformalDecision,
    FeatureDriver,
    MaintenanceAlertPayload,
    route_severity_and_action,
)
from cnc_monitoring.reliability.conformal import ClassConditionalConformal
from cnc_monitoring.splits.benchmarks import SplitRole

BAND_REGEX = re.compile(r"^(?P<axis>[xyz])_band_(?P<lo>\d+)_(?P<hi>\d+)_ratio$")
AXIS_PREFIX_REGEX = re.compile(r"^(?P<axis>[xyz])_(?P<rest>.+)$")


def parse_feature_physics(feature_name: str) -> tuple[str, str, str | None]:
    """Map feature name to (axis, domain, band_hz)."""
    m_band = BAND_REGEX.match(feature_name)
    if m_band:
        return (
            m_band.group("axis"),
            "frequency",
            f"{m_band.group('lo')}-{m_band.group('hi')} Hz",
        )
    m_ax = AXIS_PREFIX_REGEX.match(feature_name)
    if m_ax:
        ax = m_ax.group("axis")
        rest = m_ax.group("rest")
        if rest in {"log_total_power", "spectral_centroid", "peak_freq", "spectral_entropy"}:
            return (ax, "frequency", None)
        if rest == "energy_share":
            return (ax, "coupling", None)
        return (ax, "time", None)
    return ("coupling", "coupling", None)


def compute_physical_xai_and_alerts(
    manifest: pd.DataFrame,
    splits: pd.DataFrame,
    feat_df: pd.DataFrame,
    benchmark: str = "temporal_drift",
    fold_id: str = "2019_to_2020_2021",
    alpha: float = 0.10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[MaintenanceAlertPayload]]:
    """Compute exact LightGBM TreeSHAP axis/band summaries and sample JSON alerts."""
    fold = splits[(splits["benchmark"] == benchmark) & (splits["fold_id"] == fold_id)]
    tr_ids = fold.loc[fold["role"] == SplitRole.TRAIN.value, "sample_id"].to_numpy()
    ca_ids = fold.loc[fold["role"] == SplitRole.CAL.value, "sample_id"].to_numpy()
    te_ids = fold.loc[fold["role"] == SplitRole.TEST.value, "sample_id"].to_numpy()

    meta = manifest.set_index("sample_id")
    feat_cols = [c for c in feat_df.columns if c != "sample_id"]
    feat_idx = feat_df.set_index("sample_id")

    x_tr = feat_idx.loc[tr_ids, feat_cols].to_numpy(dtype=np.float64)
    y_tr = meta.loc[tr_ids, "target"].to_numpy()
    x_ca = feat_idx.loc[ca_ids, feat_cols].to_numpy(dtype=np.float64)
    y_ca = meta.loc[ca_ids, "target"].to_numpy()
    x_te = feat_idx.loc[te_ids, feat_cols].to_numpy(dtype=np.float64)
    y_te = meta.loc[te_ids, "target"].to_numpy()

    model = SupervisedLGBM(seed=seed).fit(x_tr, y_tr)
    cal_scores = model.score(x_ca)
    test_scores = model.score(x_te)

    # Exact TreeSHAP (n_samples, n_features + 1); last column is bias/expected value
    shap_all = np.asarray(model.clf.predict(x_te, pred_contrib=True), dtype=np.float64)
    shap_vals = shap_all[:, :-1]

    # Global attribution on true bad samples vs all test samples
    bad_mask = y_te == 1
    mean_abs_all = np.mean(np.abs(shap_vals), axis=0)
    mean_abs_bad = np.mean(np.abs(shap_vals[bad_mask]), axis=0)
    mean_signed_bad = np.mean(shap_vals[bad_mask], axis=0)

    feat_summary_rows: list[dict[str, Any]] = []
    for col, ma_all, ma_bad, ms_bad in zip(
        feat_cols, mean_abs_all, mean_abs_bad, mean_signed_bad, strict=True
    ):
        axis, domain, band = parse_feature_physics(col)
        feat_summary_rows.append(
            {
                "feature": col,
                "axis": axis,
                "domain": domain,
                "band_hz": band or "non_band",
                "mean_abs_shap_all": round(float(ma_all), 4),
                "mean_abs_shap_bad": round(float(ma_bad), 4),
                "mean_signed_shap_bad": round(float(ms_bad), 4),
            }
        )
    feat_xai_df = pd.DataFrame(feat_summary_rows).sort_values(
        "mean_abs_shap_bad", ascending=False
    )

    axis_xai_df = (
        feat_xai_df.groupby("axis", as_index=False)[["mean_abs_shap_all", "mean_abs_shap_bad"]]
        .sum()
        .sort_values("mean_abs_shap_bad", ascending=False)
    )
    axis_xai_df["bad_share_pct"] = (
        axis_xai_df["mean_abs_shap_bad"] / axis_xai_df["mean_abs_shap_bad"].sum() * 100.0
    ).round(2)

    # Build calibrated conformal decisions + 3 representative validated JSON alerts
    cp = ClassConditionalConformal(alpha=alpha).fit(cal_scores, y_ca)
    decisions, p_good, p_bad = cp.decide(test_scores)

    alerts: list[MaintenanceAlertPayload] = []
    # Pick 1 confident BAD (true positive), 1 ABSTAIN, 1 confident GOOD
    wanted_targets = [
        (ConformalDecision.BAD, 1),
        (ConformalDecision.ABSTAIN, None),
        (ConformalDecision.GOOD, 0),
    ]
    for target_dec, target_y in wanted_targets:
        chosen_idx = _find_representative_index(decisions, test_scores, y_te, target_dec, target_y)
        if chosen_idx is None:
            continue
        alerts.append(
            _build_alert_payload(
                sample_id=str(te_ids[chosen_idx]),
                meta_row=meta.loc[te_ids[chosen_idx]],
                feat_cols=feat_cols,
                x_row=x_te[chosen_idx],
                shap_row=shap_vals[chosen_idx],
                score=float(test_scores[chosen_idx]),
                alpha=alpha,
                pg=float(p_good[chosen_idx]),
                pb=float(p_bad[chosen_idx]),
                decision=decisions[chosen_idx],
            )
        )

    return feat_xai_df, axis_xai_df, alerts


def _find_representative_index(
    decisions: list[ConformalDecision],
    scores: np.ndarray,
    y_true: np.ndarray,
    target_dec: ConformalDecision,
    target_y: int | None,
) -> int | None:
    candidates = [
        i
        for i, d in enumerate(decisions)
        if d is target_dec and (target_y is None or int(y_true[i]) == target_y)
    ]
    if not candidates:
        candidates = [i for i, d in enumerate(decisions) if d is target_dec]
    if not candidates:
        return None
    if target_dec is ConformalDecision.BAD:
        return max(candidates, key=lambda i: float(scores[i]))
    if target_dec is ConformalDecision.GOOD:
        return min(candidates, key=lambda i: float(scores[i]))
    # For ABSTAIN, pick highest-score uncertain case (most critical for review)
    return max(candidates, key=lambda i: float(scores[i]))


def _build_alert_payload(
    sample_id: str,
    meta_row: pd.Series,
    feat_cols: list[str],
    x_row: np.ndarray,
    shap_row: np.ndarray,
    score: float,
    alpha: float,
    pg: float,
    pb: float,
    decision: ConformalDecision,
) -> MaintenanceAlertPayload:
    order = np.argsort(np.abs(shap_row))[::-1][:5]
    drivers: list[FeatureDriver] = []
    axis_totals: dict[str, float] = {"x": 0.0, "y": 0.0, "z": 0.0}
    band_totals: dict[str, float] = {}

    for col, sv in zip(feat_cols, shap_row, strict=True):
        ax, _, band = parse_feature_physics(col)
        if ax in axis_totals:
            axis_totals[ax] += abs(float(sv))
        if band is not None:
            band_totals[band] = band_totals.get(band, 0.0) + abs(float(sv))

    for idx in order:
        col = feat_cols[int(idx)]
        ax, domain, band = parse_feature_physics(col)
        drivers.append(
            FeatureDriver(
                feature=col,
                axis=ax,
                domain=domain,
                band_hz=band,
                feature_value=round(float(x_row[int(idx)]), 4),
                shap_value=round(float(shap_row[int(idx)]), 4),
            )
        )

    dominant_axis = max(axis_totals, key=lambda k: axis_totals[k])
    dominant_band = max(band_totals, key=lambda k: band_totals[k]) if band_totals else None
    severity, needs_review, action = route_severity_and_action(
        decision, dominant_axis, dominant_band
    )

    return MaintenanceAlertPayload(
        sample_id=sample_id,
        machine_id=str(meta_row["machine_id"]),
        operation_id=str(meta_row["operation_id"]),
        timeframe=str(meta_row["timeframe"]),
        model_name="sup_lgbm",
        anomaly_score=round(score, 4),
        conformal_alpha=alpha,
        p_value_good=round(pg, 4),
        p_value_bad=round(pb, 4),
        conformal_decision=decision,
        severity=severity,
        requires_human_review=needs_review,
        dominant_axis=dominant_axis,
        dominant_frequency_band_hz=dominant_band,
        top_drivers=drivers,
        recommended_action=action,
    )
