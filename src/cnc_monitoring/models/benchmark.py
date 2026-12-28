"""Step 3 dual-paradigm 6-model benchmark runner and report generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cnc_monitoring.config import (
    FEATURES_PATH,
    MODELS_REPORT_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DATA_DIR,
    SPLITS_DIR,
    WINDOWS_PATH,
)
from cnc_monitoring.features.vibration import run_feature_pipeline
from cnc_monitoring.models.deep import OneClass1DAE, Supervised1DCNN
from cnc_monitoring.models.tabular import (
    OneClassIForest,
    OneClassMahalanobis,
    SupervisedLGBM,
    SupervisedLogReg,
)
from cnc_monitoring.splits.benchmarks import SplitRole

MODEL_ORDER: tuple[str, ...] = (
    "sup_logreg",
    "sup_lgbm",
    "sup_1dcnn",
    "oc_mahalanobis",
    "oc_iforest",
    "oc_1dae",
)

BENCHMARK_ORDER: tuple[str, ...] = (
    "random_stratified",
    "temporal_drift",
    "lomo",
    "group_operation",
)


def _compute_cal_threshold_metrics(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    test_scores: np.ndarray,
    test_y: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Calibrate threshold on cal_good at (1-alpha), return (thresh, recall, fpr)."""
    cal_good = cal_scores[cal_y == 0]
    n = len(cal_good)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    thresh = float(np.quantile(cal_good, q_level, method="higher"))

    preds = (test_scores > thresh).astype(int)
    pos_mask = test_y == 1
    neg_mask = test_y == 0
    recall = float(np.mean(preds[pos_mask])) if np.any(pos_mask) else 0.0
    fpr = float(np.mean(preds[neg_mask])) if np.any(neg_mask) else 0.0
    return thresh, recall, fpr


def run_step3_pipeline(
    manifest_path: Path = PROCESSED_DATA_DIR / "manifest.parquet",
    splits_path: Path = SPLITS_DIR / "benchmark_splits.parquet",
    features_path: Path = FEATURES_PATH,
    windows_path: Path = WINDOWS_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
    report_dir: Path = MODELS_REPORT_DIR,
    force_recompute_features: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all 6 models across all 15 folds, persist OOF scores, metrics, report, and plot."""
    t0 = time.perf_counter()
    if force_recompute_features or not features_path.exists() or not windows_path.exists():
        print("Extracting DC-free tri-axial vibration features and waveform windows...")
        feat_df, windows_arr = run_feature_pipeline(
            manifest_path=manifest_path,
            features_path=features_path,
            windows_path=windows_path,
        )
        win_sample_ids = feat_df["sample_id"].to_numpy()
    else:
        feat_df = pd.read_parquet(features_path)
        npz = np.load(windows_path, allow_pickle=False)
        win_sample_ids = npz["sample_ids"]
        windows_arr = npz["windows"]

    manifest = pd.read_parquet(manifest_path)
    splits = pd.read_parquet(splits_path)

    # Align everything strictly by sample_id index
    feat_cols = [c for c in feat_df.columns if c != "sample_id"]
    feat_indexed = feat_df.set_index("sample_id")
    meta_indexed = manifest.set_index("sample_id")
    win_id_to_pos = {sid: idx for idx, sid in enumerate(win_sample_ids)}

    metric_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []

    fold_groups = list(splits.groupby(["benchmark", "fold_id"], sort=False))
    for fold_idx, ((benchmark, fold_id), group) in enumerate(fold_groups):
        tr_ids = group.loc[group["role"] == SplitRole.TRAIN.value, "sample_id"].to_numpy()
        ca_ids = group.loc[group["role"] == SplitRole.CAL.value, "sample_id"].to_numpy()
        te_ids = group.loc[group["role"] == SplitRole.TEST.value, "sample_id"].to_numpy()

        y_tr = meta_indexed.loc[tr_ids, "target"].to_numpy()
        y_ca = meta_indexed.loc[ca_ids, "target"].to_numpy()
        y_te = meta_indexed.loc[te_ids, "target"].to_numpy()

        x_tr = feat_indexed.loc[tr_ids, feat_cols].to_numpy(dtype=np.float64)
        x_ca = feat_indexed.loc[ca_ids, feat_cols].to_numpy(dtype=np.float64)
        x_te = feat_indexed.loc[te_ids, feat_cols].to_numpy(dtype=np.float64)

        w_tr = windows_arr[[win_id_to_pos[s] for s in tr_ids]]
        w_ca = windows_arr[[win_id_to_pos[s] for s in ca_ids]]
        w_te = windows_arr[[win_id_to_pos[s] for s in te_ids]]

        seed = 42 + fold_idx
        tabular_models = [
            SupervisedLogReg(seed=seed),
            SupervisedLGBM(seed=seed),
            OneClassMahalanobis(),
            OneClassIForest(seed=seed),
        ]
        deep_models = [
            Supervised1DCNN(seed=seed),
            OneClass1DAE(seed=seed),
        ]

        print(f"[{fold_idx + 1}/{len(fold_groups)}] {benchmark} / {fold_id} ...")

        for model in tabular_models:
            model.fit(x_tr, y_tr)
            s_ca = model.score(x_ca)
            s_te = model.score(x_te)
            _record_fold_result(
                benchmark, fold_id, model.name, model.paradigm,
                ca_ids, y_ca, s_ca, te_ids, y_te, s_te,
                metric_rows, oof_frames,
            )

        for model in deep_models:
            model.fit(w_tr, y_tr)
            s_ca = model.score(w_ca)
            s_te = model.score(w_te)
            _record_fold_result(
                benchmark, fold_id, model.name, model.paradigm,
                ca_ids, y_ca, s_ca, te_ids, y_te, s_te,
                metric_rows, oof_frames,
            )

    metrics_df = pd.DataFrame(metric_rows)
    oof_df = pd.concat(oof_frames, ignore_index=True)

    predictions_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    oof_df.to_parquet(predictions_dir / "step3_oof_scores.parquet", index=False)
    metrics_df.to_csv(report_dir / "step3_fold_metrics.csv", index=False)

    summary_json = _build_summary_json(metrics_df, elapsed_sec=time.perf_counter() - t0)
    (report_dir / "step3_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_text = _render_markdown_report(metrics_df, len(feat_cols))
    (report_dir / "step3_benchmark_report.md").write_text(md_text, encoding="utf-8")

    _plot_benchmark_heatmap(metrics_df, report_dir / "step3_benchmark_summary.png")
    return metrics_df, oof_df


def _record_fold_result(
    benchmark: str,
    fold_id: str,
    model_name: str,
    paradigm: str,
    ca_ids: np.ndarray,
    y_ca: np.ndarray,
    s_ca: np.ndarray,
    te_ids: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
    metric_rows: list[dict[str, Any]],
    oof_frames: list[pd.DataFrame],
) -> None:
    roc = float(roc_auc_score(y_te, s_te))
    pr = float(average_precision_score(y_te, s_te))
    thresh, recall_at_5, test_fpr_at_5 = _compute_cal_threshold_metrics(
        s_ca, y_ca, s_te, y_te, alpha=0.05
    )
    metric_rows.append(
        {
            "benchmark": benchmark,
            "fold_id": fold_id,
            "model": model_name,
            "paradigm": paradigm,
            "test_n": int(len(y_te)),
            "test_bad": int(np.sum(y_te)),
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr, 4),
            "recall_at_cal_fpr5": round(recall_at_5, 4),
            "actual_test_fpr_at_cal5": round(test_fpr_at_5, 4),
            "cal_threshold_95": round(thresh, 6),
        }
    )
    oof_frames.append(
        pd.DataFrame(
            {
                "benchmark": benchmark,
                "fold_id": fold_id,
                "model": model_name,
                "paradigm": paradigm,
                "role": np.concatenate(
                    [np.full(len(ca_ids), "cal"), np.full(len(te_ids), "test")]
                ),
                "sample_id": np.concatenate([ca_ids, te_ids]),
                "target": np.concatenate([y_ca, y_te]),
                "score": np.concatenate([s_ca, s_te]),
            }
        )
    )


def _build_summary_json(metrics_df: pd.DataFrame, elapsed_sec: float) -> dict[str, Any]:
    out: dict[str, Any] = {
        "elapsed_sec": round(elapsed_sec, 1),
        "total_evaluations": int(len(metrics_df)),
    }
    for col in ("pr_auc", "roc_auc", "recall_at_cal_fpr5", "actual_test_fpr_at_cal5"):
        piv = (
            metrics_df.pivot_table(index="benchmark", columns="model", values=col, aggfunc="mean")
            .reindex(index=list(BENCHMARK_ORDER), columns=list(MODEL_ORDER))
            .round(4)
        )
        out[f"mean_{col}"] = piv.to_dict()
    return out


def _render_markdown_report(metrics_df: pd.DataFrame, n_features: int) -> str:
    def _piv(col: str) -> pd.DataFrame:
        return (
            metrics_df.pivot_table(index="benchmark", columns="model", values=col, aggfunc="mean")
            .reindex(index=list(BENCHMARK_ORDER), columns=list(MODEL_ORDER))
            .round(4)
        )

    lines = [
        "# Step 3 — Physics Feature Engineering & Dual-Paradigm 6-Model Benchmark",
        "",
        "## 1. Setup Summary",
        "",
        f"- **Tabular features**: `{n_features}` DC-free, duration-invariant tri-axial features "
        "(time-domain RMS/MAD/kurtosis/skew/crest/impulse/ZCR + Welch PSD 8 sub-band energy ratios/"
        "centroid/peak/entropy + cross-axis coupling).",
        "- **Deep waveform input**: 6 evenly spaced `2048`-sample (`1.024s`) DC-removed windows "
        "per file, standardized on `train` fold channel std, aggregated by `sample_id`.",
        "- **Supervised models** (`train` good + bad): `sup_logreg`, `sup_lgbm`, `sup_1dcnn`.",
        "- **One-class models** (`train` good-only): `oc_mahalanobis`, `oc_iforest`, `oc_1dae`.",
        "",
        "## 2. Primary Metric: Mean PR-AUC (Average Precision, 4.11% Anomaly Rate)",
        "",
        _piv("pr_auc").to_markdown(),
        "",
        "## 3. Mean ROC-AUC",
        "",
        _piv("roc_auc").to_markdown(),
        "",
        "## 4. Operational Point: Recall at Calibrated 5% FPR (`cal_good` 95th percentile)",
        "",
        _piv("recall_at_cal_fpr5").to_markdown(),
        "",
        "## 5. False Alarm Drift Check: Actual Test FPR at Calibrated 5% Threshold",
        "",
        "Target is `≤ 0.05`. Values far above `0.05` quantify real-world threshold drift under "
        "temporal/machine shift (directly motivating Step 4 Conformal calibration).",
        "",
        _piv("actual_test_fpr_at_cal5").to_markdown(),
        "",
        "## 6. Temporal Drift & LOMO Per-Fold Breakdown",
        "",
        metrics_df[metrics_df["benchmark"].isin(["temporal_drift", "lomo"])][
            [
                "benchmark",
                "fold_id",
                "model",
                "pr_auc",
                "roc_auc",
                "recall_at_cal_fpr5",
                "actual_test_fpr_at_cal5",
            ]
        ].to_markdown(index=False),
        "",
    ]
    return "\n".join(lines)


def _plot_benchmark_heatmap(metrics_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
    panels = [
        ("pr_auc", "Mean PR-AUC (Primary Imbalanced Metric)", "YlGnBu", 0.0, 1.0),
        ("roc_auc", "Mean ROC-AUC", "YlGnBu", 0.4, 1.0),
    ]
    for ax, (col, title, cmap, vmin, vmax) in zip(axes, panels, strict=True):
        piv = (
            metrics_df.pivot_table(index="benchmark", columns="model", values=col, aggfunc="mean")
            .reindex(index=list(BENCHMARK_ORDER), columns=list(MODEL_ORDER))
        )
        im = ax.imshow(piv.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels(MODEL_ORDER, rotation=25, ha="right", fontsize=9)
        ax.set_yticks(range(len(BENCHMARK_ORDER)))
        ax.set_yticklabels(BENCHMARK_ORDER, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Vertical divider between supervised and one-class models
        ax.axvline(2.5, color="black", linewidth=1.8, linestyle="--")

        for i in range(len(BENCHMARK_ORDER)):
            for j in range(len(MODEL_ORDER)):
                val = piv.iloc[i, j]
                txt_color = "white" if val > (vmin + vmax) * 0.62 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=9)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Step 3 Dual-Paradigm Benchmark: Supervised (Left) vs. Good-Only One-Class (Right)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    metrics_df, _ = run_step3_pipeline()
    print("\n=== Step 3 Mean PR-AUC (Benchmark x Model) ===")
    print(
        metrics_df.pivot_table(index="benchmark", columns="model", values="pr_auc", aggfunc="mean")
        .reindex(index=list(BENCHMARK_ORDER), columns=list(MODEL_ORDER))
        .round(4)
    )
    print("\n=== Step 3 Mean ROC-AUC (Benchmark x Model) ===")
    print(
        metrics_df.pivot_table(index="benchmark", columns="model", values="roc_auc", aggfunc="mean")
        .reindex(index=list(BENCHMARK_ORDER), columns=list(MODEL_ORDER))
        .round(4)
    )


if __name__ == "__main__":
    main()
