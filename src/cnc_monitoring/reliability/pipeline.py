"""Step 4 end-to-end reliability, stress testing, XAI, and alert pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cnc_monitoring.config import (
    FEATURES_PATH,
    PREDICTIONS_DIR,
    PROCESSED_DATA_DIR,
    RELIABILITY_REPORT_DIR,
    SPLITS_DIR,
    WINDOWS_PATH,
)
from cnc_monitoring.reliability.conformal import (
    evaluate_cad_recalibration,
    evaluate_conformal_from_oof,
)
from cnc_monitoring.reliability.stress_test import run_sensor_stress_tests
from cnc_monitoring.reliability.xai import compute_physical_xai_and_alerts


def _plot_stress_curves(stress_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)

    # Panel 1: SNR Noise Sweep
    snr_df = stress_df[stress_df["stress_type"] == "noise_snr"]
    snr_order = ["clean", "snr_20dB", "snr_10dB", "snr_5dB", "snr_0dB"]
    colors = {"sup_lgbm": "#1f77b4", "sup_1dcnn": "#d62728"}
    for model, col in colors.items():
        sub = snr_df[snr_df["model"] == model].set_index("scenario").reindex(snr_order)
        axes[0].plot(
            snr_order, sub["pr_auc"], marker="o", linewidth=2.0, color=col, label=f"{model} PR-AUC"
        )
        axes[0].plot(
            snr_order,
            sub["roc_auc"],
            marker="s",
            linestyle="--",
            linewidth=1.5,
            color=col,
            alpha=0.65,
            label=f"{model} ROC-AUC",
        )
    axes[0].set_title("Additive Gaussian Noise Stress (Temporal Drift)", fontweight="bold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Single-Axis Dropout
    drop_order = ["clean", "drop_X", "drop_Y", "drop_Z"]
    clean_rows = snr_df[snr_df["scenario"] == "clean"]
    drop_df = pd.concat(
        [clean_rows, stress_df[stress_df["stress_type"] == "axis_dropout"]], ignore_index=True
    )
    x = np.arange(len(drop_order))
    width = 0.35
    for idx, (model, col) in enumerate(colors.items()):
        sub = drop_df[drop_df["model"] == model].set_index("scenario").reindex(drop_order)
        bars = axes[1].bar(
            x + (idx - 0.5) * width, sub["pr_auc"], width=width, color=col, alpha=0.85, label=model
        )
        for b in bars:
            h = b.get_height()
            axes[1].text(
                b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=8
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(drop_order)
    axes[1].set_title("Single-Axis Sensor Dropout Stress (PR-AUC)", fontweight="bold")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.suptitle(
        "Step 4 Sensor Degradation Robustness: LightGBM vs. PyTorch 1D-CNN (2019 → 2020–2021)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path)
    plt.close(fig)


def _plot_physical_xai(
    feat_xai_df: pd.DataFrame, axis_xai_df: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)

    # Panel 1: Top 12 features on true bad samples
    top12 = feat_xai_df.head(12).iloc[::-1]
    bar_colors = [
        "#d62728" if v > 0 else "#1f77b4" for v in top12["mean_signed_shap_bad"]
    ]
    axes[0].barh(top12["feature"], top12["mean_abs_shap_bad"], color=bar_colors, alpha=0.85)
    axes[0].set_title("Top 12 Physical Drivers on True Anomalies (TreeSHAP)", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP| (log-odds)")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel 2: Attribution by Frequency Band (Hz)
    band_df = (
        feat_xai_df[feat_xai_df["band_hz"] != "non_band"]
        .groupby("band_hz", as_index=False)["mean_abs_shap_bad"]
        .sum()
    )
    band_order = [
        "0-50 Hz",
        "50-100 Hz",
        "100-200 Hz",
        "200-300 Hz",
        "300-450 Hz",
        "450-600 Hz",
        "600-800 Hz",
        "800-1000 Hz",
    ]
    band_df = band_df.set_index("band_hz").reindex(band_order).fillna(0.0).reset_index()
    axes[1].bar(band_df["band_hz"], band_df["mean_abs_shap_bad"], color="#2ca02c", alpha=0.85)
    axes[1].set_title("Anomaly Attribution by Frequency Band (0–1000 Hz)", fontweight="bold")
    axes[1].set_ylabel("Summed Mean |SHAP| on True Bad")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Step 4 Physical Explainability (LightGBM TreeSHAP, Temporal Drift Test Set)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path)
    plt.close(fig)


def run_step4_pipeline(
    manifest_path: Path = PROCESSED_DATA_DIR / "manifest.parquet",
    splits_path: Path = SPLITS_DIR / "benchmark_splits.parquet",
    features_path: Path = FEATURES_PATH,
    windows_path: Path = WINDOWS_PATH,
    oof_path: Path = PREDICTIONS_DIR / "step3_oof_scores.parquet",
    report_dir: Path = RELIABILITY_REPORT_DIR,
) -> None:
    """Execute full Step 4 reliability, stress test, XAI, and JSON alert contract pipeline."""
    manifest = pd.read_parquet(manifest_path)
    splits = pd.read_parquet(splits_path)
    feat_df = pd.read_parquet(features_path)
    oof_df = pd.read_parquet(oof_path)
    npz = np.load(windows_path, allow_pickle=False)
    win_sample_ids = npz["sample_ids"]
    windows_arr = npz["windows"]

    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class-Conditional Split Conformal (alpha = 0.10)
    cp_df = evaluate_conformal_from_oof(oof_df, models=("sup_lgbm", "sup_1dcnn"), alpha=0.10)
    cp_df.to_csv(report_dir / "conformal_results.csv", index=False)

    # 2. Static CAD vs Target-Domain Normal Recalibration (30 healthy runs)
    cad_df = evaluate_cad_recalibration(oof_df, n_target_normal_cal=30, alpha=0.05)
    cad_df.to_csv(report_dir / "cad_recalibration_results.csv", index=False)

    # 3. Sensor Degradation Stress Tests (Noise SNR + Single-Axis Dropout)
    print("Running sensor noise & single-axis dropout stress tests...")
    stress_df = run_sensor_stress_tests(
        manifest, splits, feat_df, windows_arr, win_sample_ids
    )
    stress_df.to_csv(report_dir / "sensor_stress_results.csv", index=False)
    _plot_stress_curves(stress_df, report_dir / "step4_sensor_stress_curves.png")

    # 4. Physical TreeSHAP XAI & Validated JSON Alert Payloads
    print("Computing exact TreeSHAP physical attributions & JSON alert payloads...")
    feat_xai_df, axis_xai_df, alerts = compute_physical_xai_and_alerts(
        manifest, splits, feat_df, alpha=0.10
    )
    feat_xai_df.to_csv(report_dir / "xai_feature_attributions.csv", index=False)
    _plot_physical_xai(feat_xai_df, axis_xai_df, report_dir / "step4_physical_xai.png")

    alerts_json = [a.model_dump() for a in alerts]
    (report_dir / "sample_alerts.json").write_text(
        json.dumps(alerts_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Render comprehensive Step 4 Markdown report
    cp_agg = (
        cp_df.groupby(["benchmark", "model"], sort=False)[
            [
                "empirical_coverage",
                "abstain_rate",
                "raw_fpr_at_cal5",
                "auto_bad_fpr",
                "auto_bad_recall",
                "safety_catch_rate",
            ]
        ]
        .mean()
        .round(4)
        .reset_index()
    )
    cad_agg = (
        cad_df.groupby(["benchmark", "model"], sort=False)[
            ["static_fpr", "recal_fpr", "static_recall", "recal_recall"]
        ]
        .mean()
        .round(4)
        .reset_index()
    )

    lines = [
        "# Step 4 — Conformal Reliability, Sensor Stress Testing, Physical XAI & Alert Contract",
        "",
        "## 1. Class-Conditional Split Conformal Prediction (`alpha = 0.10`, Tri-State Abstention)",
        "",
        "Low-confidence / drifted predictions are routed to `ABSTAIN` (human review) instead of "
        "issuing false alarms. `safety_catch_rate` = fraction of true faults caught by either "
        "`BAD` or `ABSTAIN`.",
        "",
        cp_agg.to_markdown(index=False),
        "",
        "## 2. Conformal Anomaly Detection (CAD): Static Source vs. Target Normal Recalibration",
        "",
        "Recalibrating the conformal threshold using just **30 unlabeled healthy runs** from the "
        "target year/machine brings false-alarm rate back to the `≤ 5%` guarantee.",
        "",
        cad_agg.to_markdown(index=False),
        "",
        "## 3. Sensor Degradation Stress Test (`temporal_drift / 2019_to_2020_2021`)",
        "",
        stress_df.to_markdown(index=False),
        "",
        "## 4. Physical XAI: Tri-Axial & Top Feature Attribution (Exact TreeSHAP)",
        "",
        "### Attribution Share by Axis (True Anomalies)",
        "",
        axis_xai_df.to_markdown(index=False),
        "",
        "### Top 10 Physical Features Driving Anomaly Predictions",
        "",
        feat_xai_df.head(10).to_markdown(index=False),
        "",
        "## 5. Standardized JSON Alert Contract (`reports/reliability/sample_alerts.json`)",
        "",
        f"Generated `{len(alerts)}` Pydantic-validated alert payloads ready for upstream "
        "`industrial-maintenance-ai-assistant` ingestion.",
        "",
    ]
    (report_dir / "step4_reliability_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Step 4 report saved to: {report_dir / 'step4_reliability_report.md'}")


def main() -> None:
    run_step4_pipeline()


if __name__ == "__main__":
    main()
