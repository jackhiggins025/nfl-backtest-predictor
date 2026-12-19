"""NFL prediction models: Rolling Efficiency, Regularized Pure Ensemble, and Market-Informed Ensemble."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import ENSEMBLE_FEATURE_COLS, ROLLING_FEATURE_COLS


def _make_logistic(c_reg: float) -> LogisticRegression:
    """Create L2-regularized LogisticRegression compatible with both sklearn <1.10 and >=1.10."""
    sig = inspect.signature(LogisticRegression.__init__)
    if "alpha" in sig.parameters:
        return LogisticRegression(alpha=1.0 / c_reg, max_iter=1000)
    return LogisticRegression(C=c_reg, max_iter=1000)


def _binary_target_mask(y_win: np.ndarray) -> np.ndarray:
    """Exclude ties (y == 0.5) when fitting binary classifiers."""
    return (y_win == 0.0) | (y_win == 1.0)


@dataclass
class RollingEfficiencyModel:
    """Model 2: Pure rolling efficiency + situational features (no Elo, no Vegas)."""

    c_reg: float = 0.15
    ridge_alpha: float = 80.0

    def __post_init__(self) -> None:
        self.clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", _make_logistic(self.c_reg)),
            ]
        )
        self.reg = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.ridge_alpha)),
            ]
        )

    def fit(self, X: pd.DataFrame, y_win: np.ndarray, y_margin: np.ndarray) -> "RollingEfficiencyModel":
        X_sub = X[ROLLING_FEATURE_COLS]
        mask = _binary_target_mask(y_win)
        self.clf.fit(X_sub.loc[mask], y_win[mask].astype(int))
        self.reg.fit(X_sub, y_margin)
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X_sub = X[ROLLING_FEATURE_COLS]
        probs = self.clf.predict_proba(X_sub)[:, 1]
        margins = self.reg.predict(X_sub)
        return probs, margins


@dataclass
class RegularizedEnsembleModel:
    """Model 3: Regularized Pure Ensemble (Logistic + Gradient Boosted + Dynamic Elo).

    Uses ZERO betting market / Vegas inputs so its spread projections are 100%
    independent of Vegas closing lines for honest ATS edge evaluation.
    """

    w_lr: float = 0.45
    w_gb: float = 0.20
    w_elo: float = 0.35
    random_state: int = 42

    def __post_init__(self) -> None:
        self.lr_clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", _make_logistic(0.12)),
            ]
        )
        self.gb_clf = GradientBoostingClassifier(
            n_estimators=90,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=35,
            subsample=0.8,
            random_state=self.random_state,
        )
        self.ridge_reg = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=100.0)),
            ]
        )
        self.gb_reg = GradientBoostingRegressor(
            n_estimators=90,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=35,
            subsample=0.8,
            random_state=self.random_state,
        )

    def fit(self, X: pd.DataFrame, y_win: np.ndarray, y_margin: np.ndarray) -> "RegularizedEnsembleModel":
        X_sub = X[ENSEMBLE_FEATURE_COLS]
        mask = _binary_target_mask(y_win)
        self.lr_clf.fit(X_sub.loc[mask], y_win[mask].astype(int))
        self.gb_clf.fit(X_sub.loc[mask], y_win[mask].astype(int))
        self.ridge_reg.fit(X_sub, y_margin)
        self.gb_reg.fit(X_sub, y_margin)
        return self

    def predict(
        self, X: pd.DataFrame, elo_prob: np.ndarray, elo_spread: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        X_sub = X[ENSEMBLE_FEATURE_COLS]
        p_lr = self.lr_clf.predict_proba(X_sub)[:, 1]
        p_gb = self.gb_clf.predict_proba(X_sub)[:, 1]
        probs = self.w_lr * p_lr + self.w_gb * p_gb + self.w_elo * elo_prob

        m_ridge = self.ridge_reg.predict(X_sub)
        m_gb = self.gb_reg.predict(X_sub)
        margins = self.w_lr * m_ridge + self.w_gb * m_gb + self.w_elo * elo_spread
        return np.clip(probs, 1e-4, 1.0 - 1e-4), margins

    def export_linear_params(self) -> dict[str, Any]:
        """Export standardized linear model weights for transparent browser Matchup Predictor."""
        lr_scaler: StandardScaler = self.lr_clf.named_steps["scaler"]
        lr: LogisticRegression = self.lr_clf.named_steps["lr"]
        r_scaler: StandardScaler = self.ridge_reg.named_steps["scaler"]
        ridge: Ridge = self.ridge_reg.named_steps["ridge"]
        return {
            "feature_cols": ENSEMBLE_FEATURE_COLS,
            "prob_model": {
                "mean": [round(float(v), 6) for v in lr_scaler.mean_],
                "scale": [round(float(v), 6) for v in lr_scaler.scale_],
                "coef": [round(float(v), 6) for v in lr.coef_[0]],
                "intercept": round(float(lr.intercept_[0]), 6),
            },
            "margin_model": {
                "mean": [round(float(v), 6) for v in r_scaler.mean_],
                "scale": [round(float(v), 6) for v in r_scaler.scale_],
                "coef": [round(float(v), 6) for v in ridge.coef_],
                "intercept": round(float(ridge.intercept_), 6),
            },
        }


@dataclass
class MarketInformedEnsembleModel:
    """Reference Model 4: Blends Pure Regularized Ensemble with Vegas closing line."""

    c_reg: float = 0.25

    def __post_init__(self) -> None:
        self.clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", _make_logistic(self.c_reg)),
            ]
        )

    def fit(
        self,
        pure_prob: np.ndarray,
        vegas_prob: np.ndarray,
        vegas_spread: np.ndarray,
        y_win: np.ndarray,
    ) -> "MarketInformedEnsembleModel":
        X = np.column_stack([pure_prob, vegas_prob, vegas_spread])
        mask = _binary_target_mask(y_win)
        self.clf.fit(X[mask], y_win[mask].astype(int))
        return self

    def predict(
        self,
        pure_prob: np.ndarray,
        vegas_prob: np.ndarray,
        vegas_spread: np.ndarray,
    ) -> np.ndarray:
        X = np.column_stack([pure_prob, vegas_prob, vegas_spread])
        return np.clip(self.clf.predict_proba(X)[:, 1], 1e-4, 1.0 - 1e-4)
