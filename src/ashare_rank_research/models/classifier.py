"""Sklearn classifier fallback when LightGBM is unavailable.

Uses sklearn RandomForestClassifier to predict label_quantile (multi-class).
Output is ``score`` = predicted probability of top quantile, used for
cross-sectional ranking per trade_date.

This is a fallback only — LGBMRanker is preferred.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


class ClassifierFallback:
    """Sklearn classifier fallback for ranking via multi-class classification.

    Predicts label_quantile, then uses P(top_quantile) as the ranking score.
    """

    MODEL_NAME = "classifier_fallback"

    DEFAULT_PARAMS: dict[str, Any] = {
        "n_estimators": 100,
        "max_depth": 8,
        "min_samples_leaf": 5,
        "random_state": 42,
        "n_jobs": -1,
    }

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        label_col: str = "label_quantile",
        num_quantiles: int = 5,
    ) -> None:
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.label_col = label_col
        self.num_quantiles = num_quantiles
        self.model: RandomForestClassifier | None = None
        self.feature_cols: list[str] = []
        self._is_fitted = False

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        valid_df: pd.DataFrame | None = None,
    ) -> None:
        """Fit classifier on train data."""
        self.feature_cols = list(feature_cols)

        # Drop rows with missing labels
        mask = train_df[self.label_col].notna()
        df = train_df[mask].copy()

        X = df[feature_cols].fillna(0).values  # simple fill for sklearn
        y = df[self.label_col].astype(int).values

        self.model = RandomForestClassifier(**self.params)
        self.model.fit(X, y)
        self._is_fitted = True

        logger.info(
            f"ClassifierFallback fitted: {len(df)} samples, "
            f"{len(feature_cols)} features, "
            f"classes={sorted(self.model.classes_.tolist())}"
        )

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """Score = P(top_quantile) for cross-sectional ranking."""
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X = df[feature_cols].fillna(0).values
        proba = self.model.predict_proba(X)

        # Use probability of the highest quantile as score
        top_q = self.num_quantiles - 1
        classes = list(self.model.classes_)
        if top_q in classes:
            top_idx = classes.index(top_q)
            scores = proba[:, top_idx]
        else:
            # If top quantile not in training classes, use last class
            scores = proba[:, -1]
            logger.warning(
                f"Top quantile {top_q} not in model classes {classes}. "
                "Using last class probability."
            )

        out = df[["trade_date", "ts_code"]].copy()
        out["score"] = scores
        out["model_name"] = self.MODEL_NAME
        return out

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.MODEL_NAME,
            "params": self.params,
            "label_col": self.label_col,
            "num_quantiles": self.num_quantiles,
            "is_fitted": self._is_fitted,
        }

    def get_feature_importance(self) -> pd.DataFrame | None:
        if self.model is None:
            return None
        imp = self.model.feature_importances_
        return pd.DataFrame({
            "feature": self.feature_cols,
            "importance": imp,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
