"""Class-Conditional Split Conformal Prediction & Conformal Anomaly Detection (CAD)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cnc_monitoring.reliability.alert_schema import ConformalDecision


@dataclass(frozen=True)
class ConformalMetrics:
    """Summary metrics for a conformal classifier with abstention."""

    alpha: float
    empirical_coverage: float
    abstain_rate: float
    auto_bad_rate: float
    auto_bad_fpr: float
    auto_bad_recall: float
    safety_catch_rate: float  # (BAD or ABSTAIN) on true positives
    raw_fpr_at_cal5: float


class ClassConditionalConformal:
    """Mondrian / Class-Conditional Split Conformal predictor for imbalanced binary detection.

    Higher input score means more anomalous (`bad`, class 1).
    - Nonconformity to `good` (class 0): s(x)        -> p0(x) = P_cal_good(S >= s(x))
    - Nonconformity to `bad`  (class 1): -s(x)       -> p1(x) = P_cal_bad(S <= s(x))
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.cal_good_: np.ndarray | None = None
        self.cal_bad_: np.ndarray | None = None

    def fit(self, cal_scores: np.ndarray, cal_y: np.ndarray) -> ClassConditionalConformal:
        self.cal_good_ = np.sort(cal_scores[cal_y == 0].astype(np.float64))
        self.cal_bad_ = np.sort(cal_scores[cal_y == 1].astype(np.float64))
        if len(self.cal_good_) == 0 or len(self.cal_bad_) == 0:
            raise ValueError("Calibration fold must contain both good (0) and bad (1) samples")
        return self

    def predict_pvalues(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return finite-sample smoothed conformal p-values (p_good, p_bad)."""
        assert self.cal_good_ is not None and self.cal_bad_ is not None
        s = np.asarray(scores, dtype=np.float64)
        n0 = len(self.cal_good_)
        n1 = len(self.cal_bad_)

        # Count cal_good >= s_i
        idx_ge = np.searchsorted(self.cal_good_, s, side="left")
        count_ge = n0 - idx_ge
        p_good = (count_ge + 1.0) / (n0 + 1.0)

        # Count cal_bad <= s_i
        idx_le = np.searchsorted(self.cal_bad_, s, side="right")
        p_bad = (idx_le + 1.0) / (n1 + 1.0)
        return p_good, p_bad

    def decide(self, scores: np.ndarray) -> tuple[list[ConformalDecision], np.ndarray, np.ndarray]:
        """Map scores into {GOOD, BAD, ABSTAIN} decisions plus (p_good, p_bad)."""
        p_good, p_bad = self.predict_pvalues(scores)
        in_good = p_good > self.alpha
        in_bad = p_bad > self.alpha

        decisions: list[ConformalDecision] = []
        for g_ok, b_ok in zip(in_good, in_bad, strict=True):
            if g_ok and not b_ok:
                decisions.append(ConformalDecision.GOOD)
            elif b_ok and not g_ok:
                decisions.append(ConformalDecision.BAD)
            else:
                # Both plausible ({0,1}) or neither plausible (OOD empty set) -> ABSTAIN
                decisions.append(ConformalDecision.ABSTAIN)
        return decisions, p_good, p_bad

    def evaluate(self, test_scores: np.ndarray, test_y: np.ndarray) -> ConformalMetrics:
        """Compute coverage, abstention rate, and false-alarm reduction."""
        assert self.cal_good_ is not None
        decisions, p_good, p_bad = self.decide(test_scores)
        dec_arr = np.array([d.value for d in decisions])

        in_good = p_good > self.alpha
        in_bad = p_bad > self.alpha
        covered = np.where(test_y == 0, in_good, in_bad)

        neg = test_y == 0
        pos = test_y == 1
        auto_bad = dec_arr == ConformalDecision.BAD.value
        abstain = dec_arr == ConformalDecision.ABSTAIN.value

        # Raw 5% FPR threshold on cal_good for direct comparison
        n0 = len(self.cal_good_)
        q_level = min(np.ceil((n0 + 1) * 0.95) / n0, 1.0)
        raw_thresh = float(np.quantile(self.cal_good_, q_level, method="higher"))
        raw_fpr = float(np.mean(test_scores[neg] > raw_thresh)) if np.any(neg) else 0.0

        return ConformalMetrics(
            alpha=self.alpha,
            empirical_coverage=round(float(np.mean(covered)), 4),
            abstain_rate=round(float(np.mean(abstain)), 4),
            auto_bad_rate=round(float(np.mean(auto_bad)), 4),
            auto_bad_fpr=round(float(np.mean(auto_bad[neg])) if np.any(neg) else 0.0, 4),
            auto_bad_recall=round(float(np.mean(auto_bad[pos])) if np.any(pos) else 0.0, 4),
            safety_catch_rate=round(
                float(np.mean((auto_bad | abstain)[pos])) if np.any(pos) else 0.0, 4
            ),
            raw_fpr_at_cal5=round(raw_fpr, 4),
        )


class ConformalAnomalyDetector:
    """Good-only Conformal Anomaly Detection (CAD) with finite-sample FPR control <= alpha."""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha
        self.cal_good_: np.ndarray | None = None

    def fit(self, cal_good_scores: np.ndarray) -> ConformalAnomalyDetector:
        self.cal_good_ = np.sort(np.asarray(cal_good_scores, dtype=np.float64))
        if len(self.cal_good_) == 0:
            raise ValueError("cal_good_scores must be non-empty")
        return self

    def pvalues(self, scores: np.ndarray) -> np.ndarray:
        assert self.cal_good_ is not None
        s = np.asarray(scores, dtype=np.float64)
        n = len(self.cal_good_)
        idx_ge = np.searchsorted(self.cal_good_, s, side="left")
        return ((n - idx_ge) + 1.0) / (n + 1.0)

    def predict_anomaly(self, scores: np.ndarray) -> np.ndarray:
        return (self.pvalues(scores) <= self.alpha).astype(int)


def evaluate_conformal_from_oof(
    oof_df: pd.DataFrame,
    models: tuple[str, ...] = ("sup_lgbm", "sup_1dcnn"),
    alpha: float = 0.10,
) -> pd.DataFrame:
    """Evaluate Class-Conditional Split Conformal across all benchmarks from Step 3 OOF scores."""
    rows = []
    sub = oof_df[oof_df["model"].isin(models)]
    for (benchmark, fold_id, model), grp in sub.groupby(
        ["benchmark", "fold_id", "model"], sort=False
    ):
        cal = grp[grp["role"] == "cal"]
        tst = grp[grp["role"] == "test"]
        cp = ClassConditionalConformal(alpha=alpha).fit(
            cal["score"].to_numpy(), cal["target"].to_numpy()
        )
        m = cp.evaluate(tst["score"].to_numpy(), tst["target"].to_numpy())
        rows.append(
            {
                "benchmark": benchmark,
                "fold_id": fold_id,
                "model": model,
                "alpha": m.alpha,
                "empirical_coverage": m.empirical_coverage,
                "abstain_rate": m.abstain_rate,
                "auto_bad_fpr": m.auto_bad_fpr,
                "raw_fpr_at_cal5": m.raw_fpr_at_cal5,
                "auto_bad_recall": m.auto_bad_recall,
                "safety_catch_rate": m.safety_catch_rate,
            }
        )
    return pd.DataFrame(rows)


def evaluate_cad_recalibration(
    oof_df: pd.DataFrame,
    n_target_normal_cal: int = 30,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare static source-domain CAD vs. target-domain normal recalibration (30 good runs)."""
    rng = np.random.default_rng(seed)
    rows = []
    target_benches = ("temporal_drift", "lomo")
    sub = oof_df[oof_df["benchmark"].isin(target_benches)]

    for (benchmark, fold_id, model), grp in sub.groupby(
        ["benchmark", "fold_id", "model"], sort=False
    ):
        cal = grp[grp["role"] == "cal"]
        tst = grp[grp["role"] == "test"].reset_index(drop=True)

        # Static source-domain CAD
        src_cal_good = cal.loc[cal["target"] == 0, "score"].to_numpy()
        cad_src = ConformalAnomalyDetector(alpha=alpha).fit(src_cal_good)
        pred_src = cad_src.predict_anomaly(tst["score"].to_numpy())

        y_te = tst["target"].to_numpy()
        neg = y_te == 0
        pos = y_te == 1

        # Target-domain recalibration using n_target_normal_cal healthy runs (eval on rest)
        good_indices = np.where(neg)[0]
        if len(good_indices) <= n_target_normal_cal + 10:
            continue
        chosen = rng.choice(good_indices, size=n_target_normal_cal, replace=False)
        eval_mask = np.ones(len(tst), dtype=bool)
        eval_mask[chosen] = False

        cad_tgt = ConformalAnomalyDetector(alpha=alpha).fit(tst["score"].to_numpy()[chosen])
        pred_tgt = cad_tgt.predict_anomaly(tst["score"].to_numpy()[eval_mask])
        y_eval = y_te[eval_mask]

        rows.append(
            {
                "benchmark": benchmark,
                "fold_id": fold_id,
                "model": model,
                "static_fpr": round(float(np.mean(pred_src[neg])), 4),
                "static_recall": round(float(np.mean(pred_src[pos])), 4),
                "recal_fpr": round(float(np.mean(pred_tgt[y_eval == 0])), 4),
                "recal_recall": round(float(np.mean(pred_tgt[y_eval == 1])), 4),
            }
        )
    return pd.DataFrame(rows)
