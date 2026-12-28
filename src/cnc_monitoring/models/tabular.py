"""Tabular supervised and good-only one-class anomaly detection models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler


class AnomalyScorer(ABC):
    """Unified interface: fit on train only, output higher-is-more-anomalous scores."""

    name: str
    paradigm: str  # "supervised" or "one_class"

    @abstractmethod
    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> AnomalyScorer:
        """Fit model strictly on training fold."""

    @abstractmethod
    def score(self, x: np.ndarray) -> np.ndarray:
        """Return 1D anomaly score array (higher = more anomalous)."""


class SupervisedLogReg(AnomalyScorer):
    """Interpretable L2 Logistic Regression baseline on standardized vibration features."""

    name = "sup_logreg"
    paradigm = "supervised"

    def __init__(self, seed: int = 42) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            class_weight="balanced",
            max_iter=1500,
            random_state=seed,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> SupervisedLogReg:
        x_s = self.scaler.fit_transform(x_train)
        self.clf.fit(x_s, y_train)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        x_s = self.scaler.transform(x)
        return self.clf.predict_proba(x_s)[:, 1].astype(np.float64)


class SupervisedLGBM(AnomalyScorer):
    """Regularized LightGBM classifier tuned for small-sample extreme imbalance."""

    name = "sup_lgbm"
    paradigm = "supervised"

    def __init__(self, seed: int = 42) -> None:
        self.clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=4,
            num_leaves=15,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            class_weight="balanced",
            random_state=seed,
            # Single-threaded avoids macOS dual-libomp collision when PyTorch is in-process
            n_jobs=1,
            verbose=-1,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> SupervisedLGBM:
        self.clf.fit(x_train, y_train)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(x)[:, 1].astype(np.float64)


class OneClassMahalanobis(AnomalyScorer):
    """Good-only shrunk-covariance (Ledoit-Wolf) Mahalanobis distance (SPC baseline)."""

    name = "oc_mahalanobis"
    paradigm = "one_class"

    def __init__(self) -> None:
        self.scaler = RobustScaler()
        self.cov = LedoitWolf(assume_centered=False)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> OneClassMahalanobis:
        x_good = x_train[y_train == 0]
        x_s = self.scaler.fit_transform(x_good)
        self.cov.fit(x_s)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        x_s = self.scaler.transform(x)
        # Mahalanobis squared distance; take log1p for numerical stability
        dist2 = self.cov.mahalanobis(x_s)
        return np.log1p(np.maximum(dist2, 0.0)).astype(np.float64)


class OneClassIForest(AnomalyScorer):
    """Good-only Isolation Forest on standardized vibration features."""

    name = "oc_iforest"
    paradigm = "one_class"

    def __init__(self, seed: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=250,
            max_samples="auto",
            contamination="auto",
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> OneClassIForest:
        x_good = x_train[y_train == 0]
        x_s = self.scaler.fit_transform(x_good)
        self.model.fit(x_s)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        x_s = self.scaler.transform(x)
        # score_samples is higher for inliers -> negate so higher = more anomalous
        return (-self.model.score_samples(x_s)).astype(np.float64)
