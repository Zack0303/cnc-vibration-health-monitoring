"""Shortcut & Confounder Audit (Metadata-Only Negative Control Probes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cnc_monitoring.config import PROCESSED_DATA_DIR, SPLITS_DIR, SPLITS_REPORT_DIR
from cnc_monitoring.splits.benchmarks import SplitRole, build_all_benchmarks

PROBE_SPECS: dict[str, tuple[list[str], list[str]]] = {
    "dtype_only": ([], ["dtype"]),
    "duration_only": (["duration_sec"], []),
    "dc_offset_only": (["x_mean", "y_mean", "z_mean"], []),
    "all_shortcuts": (["duration_sec", "x_mean", "y_mean", "z_mean"], ["dtype"]),
}


def _make_probe_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def run_shortcut_audit(manifest: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Evaluate metadata-only probes across all benchmarks and folds."""
    indexed = manifest.set_index("sample_id")
    rows: list[dict[str, Any]] = []

    for (benchmark, fold_id), group in splits.groupby(["benchmark", "fold_id"], sort=False):
        train_ids = group.loc[
            group["role"].isin([SplitRole.TRAIN.value, SplitRole.CAL.value]), "sample_id"
        ]
        test_ids = group.loc[group["role"] == SplitRole.TEST.value, "sample_id"]

        train_df = indexed.loc[train_ids]
        test_df = indexed.loc[test_ids]
        y_train = train_df["target"].to_numpy()
        y_test = test_df["target"].to_numpy()
        prevalence = float(np.mean(y_test))

        for probe_name, (num_cols, cat_cols) in PROBE_SPECS.items():
            cols = num_cols + cat_cols
            pipe = _make_probe_pipeline(num_cols, cat_cols)
            pipe.fit(train_df[cols], y_train)
            probs = pipe.predict_proba(test_df[cols])[:, 1]
            rows.append(
                {
                    "benchmark": benchmark,
                    "fold_id": fold_id,
                    "probe": probe_name,
                    "test_n": int(len(y_test)),
                    "test_bad": int(y_test.sum()),
                    "test_prevalence": round(prevalence, 4),
                    "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                    "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
                }
            )

    return pd.DataFrame(rows)


def summarize_splits(manifest: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Summarize sample counts and positive counts for every benchmark fold."""
    merged = splits.merge(
        manifest[["sample_id", "target", "machine_id", "operation_id", "timeframe"]],
        on="sample_id",
        how="left",
    )
    rows: list[dict[str, Any]] = []
    for (benchmark, fold_id), g in merged.groupby(["benchmark", "fold_id"], sort=False):
        tr = g[g["role"] == SplitRole.TRAIN.value]
        ca = g[g["role"] == SplitRole.CAL.value]
        te = g[g["role"] == SplitRole.TEST.value]
        rows.append(
            {
                "benchmark": benchmark,
                "fold_id": fold_id,
                "train_n (bad)": f"{len(tr)} ({int(tr['target'].sum())})",
                "cal_n (bad)": f"{len(ca)} ({int(ca['target'].sum())})",
                "test_n (bad)": f"{len(te)} ({int(te['target'].sum())})",
                "test_bad_rate": f"{te['target'].mean() * 100:.2f}%",
                "test_scope": _describe_test_scope(benchmark, te),
            }
        )
    return pd.DataFrame(rows)


def _describe_test_scope(benchmark: str, test_df: pd.DataFrame) -> str:
    if benchmark == "temporal_drift":
        return ", ".join(sorted(test_df["timeframe"].unique()))
    if benchmark == "lomo":
        return ", ".join(sorted(test_df["machine_id"].unique()))
    if benchmark == "group_operation":
        return ", ".join(sorted(test_df["operation_id"].unique()))
    return "all machines / ops / timeframes"


def render_step2_report(
    split_summary: pd.DataFrame,
    probe_results: pd.DataFrame,
) -> str:
    """Render Step 2 Markdown report covering split tables and shortcut audit."""
    agg = (
        probe_results.groupby(["benchmark", "probe"], sort=False)
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            std_roc_auc=("roc_auc", "std"),
            mean_pr_auc=("pr_auc", "mean"),
            baseline_prevalence=("test_prevalence", "mean"),
        )
        .reset_index()
    )
    agg["std_roc_auc"] = agg["std_roc_auc"].fillna(0.0)
    for col in ("mean_roc_auc", "std_roc_auc", "mean_pr_auc", "baseline_prevalence"):
        agg[col] = agg[col].map(lambda x: f"{x:.4f}")

    pivot_roc = probe_results.pivot_table(
        index="benchmark", columns="probe", values="roc_auc", aggfunc="mean", sort=False
    ).round(4)
    pivot_pr = probe_results.pivot_table(
        index="benchmark", columns="probe", values="pr_auc", aggfunc="mean", sort=False
    ).round(4)

    lines = [
        "# Step 2 — Leakage-Free Benchmark Splits & Shortcut Audit Report",
        "",
        "## 1. Benchmark Split Coverage (`train / cal / test`)",
        "",
        "All splits operate strictly at file-level (`sample_id`) with zero overlap, "
        "and reserve 20% of non-test samples as a stratified calibration set (`cal`) "
        "for Step 4 Conformal Prediction.",
        "",
        split_summary.to_markdown(index=False),
        "",
        "## 2. Shortcut & Confounder Audit (Metadata-Only Probes)",
        "",
        "Each probe fits a balanced Logistic Regression using **ONLY non-vibration metadata** "
        "(zero access to dynamic vibration waveforms). Random guessing gives `ROC-AUC = 0.50` "
        "and `PR-AUC ≈ test_prevalence` (~0.02–0.04).",
        "",
        "### Mean ROC-AUC by Benchmark × Shortcut Probe",
        "",
        pivot_roc.to_markdown(),
        "",
        "### Mean PR-AUC by Benchmark × Shortcut Probe",
        "",
        pivot_pr.to_markdown(),
        "",
        "### Detailed Probe Summary",
        "",
        agg.to_markdown(index=False),
        "",
        "## 3. Per-Fold Shortcut Results (Temporal & LOMO Breakdown)",
        "",
        probe_results[probe_results["benchmark"].isin(["temporal_drift", "lomo"])].to_markdown(
            index=False
        ),
        "",
    ]
    return "\n".join(lines)


def run_step2_pipeline(
    manifest_path: Path = PROCESSED_DATA_DIR / "manifest.parquet",
    splits_dir: Path = SPLITS_DIR,
    report_dir: Path = SPLITS_REPORT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build & persist splits, run shortcut audit, and generate Step 2 reports."""
    manifest = pd.read_parquet(manifest_path)
    splits = build_all_benchmarks(manifest)

    splits_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    splits_path = splits_dir / "benchmark_splits.parquet"
    splits.to_parquet(splits_path, index=False)

    split_summary = summarize_splits(manifest, splits)
    probe_results = run_shortcut_audit(manifest, splits)
    probe_results.to_csv(report_dir / "shortcut_audit_results.csv", index=False)

    summary_json = {
        "total_samples": int(len(manifest)),
        "benchmarks": sorted(splits["benchmark"].unique().tolist()),
        "total_folds": int(splits[["benchmark", "fold_id"]].drop_duplicates().shape[0]),
        "probe_mean_roc_auc": (
            probe_results.pivot_table(
                index="benchmark", columns="probe", values="roc_auc", aggfunc="mean"
            )
            .round(4)
            .to_dict()
        ),
        "probe_mean_pr_auc": (
            probe_results.pivot_table(
                index="benchmark", columns="probe", values="pr_auc", aggfunc="mean"
            )
            .round(4)
            .to_dict()
        ),
    }
    (report_dir / "step2_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_text = render_step2_report(split_summary, probe_results)
    (report_dir / "step2_splits_and_shortcut_report.md").write_text(md_text, encoding="utf-8")

    return splits, split_summary, probe_results


def main() -> None:
    splits, split_summary, probe_results = run_step2_pipeline()
    print(f"Generated and validated {len(split_summary)} folds across 4 benchmarks.")
    print(f"Saved splits to: {SPLITS_DIR / 'benchmark_splits.parquet'}")
    print(f"Saved report to: {SPLITS_REPORT_DIR / 'step2_splits_and_shortcut_report.md'}")
    print("\nMean ROC-AUC of Shortcut Probes (0.50 = random):")
    print(
        probe_results.pivot_table(
            index="benchmark", columns="probe", values="roc_auc", aggfunc="mean", sort=False
        ).round(4)
    )


if __name__ == "__main__":
    main()
