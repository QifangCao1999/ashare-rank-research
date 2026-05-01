"""LightGBM LGBMRanker wrapper with strict group-by-trade_date enforcement.

P0 RULES:
  - Training data MUST be sorted by trade_date.
  - Same trade_date samples MUST be contiguous.
  - group = per-date sample counts → sum(group) == len(train).
  - y_train uses label_quantile (non-negative int, higher = better future return).
  - Model outputs ``score`` for per-date cross-sectional ranking.
  - Model NEVER outputs "predicted return".
  - forward_return_1o_5c MUST NOT be used as MSE/MAE regression target.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _lightgbm_available() -> bool:
    """Check if LightGBM can be imported."""
    try:
        importlib.import_module("lightgbm")
        return True
    except ImportError:
        return False


def _build_group(df: pd.DataFrame, date_col: str = "trade_date") -> list[int]:
    """Build group sizes for LGBMRanker from a date-sorted DataFrame.

    Validates:
      1. DataFrame is sorted by date.
      2. Same-date rows are contiguous.
      3. sum(group) == len(df).
    """
    dates = df[date_col].values
    group: list[int] = []
    i = 0
    n = len(dates)
    seen_dates: set[str] = set()

    while i < n:
        cur = dates[i]
        if cur in seen_dates:
            raise ValueError(
                f"P0 VIOLATION: date {cur} appears in non-contiguous positions. "
                "Training data must be sorted by trade_date with same-date rows contiguous."
            )
        seen_dates.add(cur)
        count = 1
        while i + count < n and dates[i + count] == cur:
            count += 1
        group.append(count)
        i += count

    total = sum(group)
    if total != n:
        raise ValueError(f"P0 VIOLATION: group sum ({total}) != data length ({n})")

    return group


class LGBMRankerModel:
    """LGBMRanker with strict group-by-trade_date."""

    MODEL_NAME = "lgbm_ranker"

    DEFAULT_PARAMS: dict[str, Any] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "n_estimators": 200,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_child_samples": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        min_group_size: int = 3,
        label_col: str = "label_quantile",
    ) -> None:
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.min_group_size = min_group_size
        self.label_col = label_col
        self.model = None
        self.feature_cols: list[str] = []
        self._is_fitted = False

    # ------------------------------------------------------------------
    def _prepare(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        date_col: str = "trade_date",
    ) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
        """Sort, filter small groups, compute group vector."""
        df = df.sort_values(date_col).reset_index(drop=True)

        # Filter out dates with too few samples
        counts = df.groupby(date_col)[date_col].transform("count")
        mask = counts >= self.min_group_size
        skipped = (~mask).sum()
        if skipped > 0:
            skipped_dates = df.loc[~mask, date_col].nunique()
            logger.warning(
                f"Skipping {skipped} rows ({skipped_dates} dates) with "
                f"group_size < {self.min_group_size}"
            )
            df = df[mask].reset_index(drop=True)

        # Drop rows with missing label
        has_label = df[self.label_col].notna()
        if (~has_label).any():
            logger.warning(f"Dropping {(~has_label).sum()} rows with missing {self.label_col}")
            df = df[has_label].reset_index(drop=True)

        group = _build_group(df, date_col)
        y = df[self.label_col].values.astype(int)

        return df, y, group

    # ------------------------------------------------------------------
    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        valid_df: pd.DataFrame | None = None,
    ) -> None:
        """Fit LGBMRanker on train data with optional validation set."""
        import lightgbm as lgb

        self.feature_cols = list(feature_cols)

        train_sorted, y_train, group_train = self._prepare(train_df, feature_cols)
        X_train = train_sorted[feature_cols].values

        eval_set = []
        eval_group = []
        eval_names = []

        if valid_df is not None and len(valid_df) > 0:
            valid_sorted, y_valid, group_valid = self._prepare(valid_df, feature_cols)
            X_valid = valid_sorted[feature_cols].values
            eval_set = [(X_train, y_train), (X_valid, y_valid)]
            eval_group = [group_train, group_valid]
            eval_names = ["train", "valid"]
        else:
            eval_set = [(X_train, y_train)]
            eval_group = [group_train]
            eval_names = ["train"]

        callbacks = [lgb.log_evaluation(period=50)]

        self.model = lgb.LGBMRanker(**self.params)
        self.model.fit(
            X_train,
            y_train,
            group=group_train,
            eval_set=eval_set,
            eval_group=eval_group,
            eval_names=eval_names,
            callbacks=callbacks,
        )
        self._is_fitted = True

        logger.info(
            f"LGBMRanker fitted: {len(train_sorted)} train samples, "
            f"{len(group_train)} groups, {len(feature_cols)} features."
        )

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """Generate cross-sectional scores. Higher = model thinks better future rank."""
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X = df[feature_cols]
        scores = self.model.predict(X)

        out = df[["trade_date", "ts_code"]].copy()
        out["score"] = scores
        out["model_name"] = self.MODEL_NAME
        return out

    # ------------------------------------------------------------------
    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.MODEL_NAME,
            "params": self.params,
            "min_group_size": self.min_group_size,
            "label_col": self.label_col,
            "n_features": len(self.feature_cols),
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

    def save_model(self, path: str) -> None:
        """Save LightGBM model to text file."""
        if self.model is None:
            raise RuntimeError("No model to save.")
        self.model.booster_.save_model(path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """Load LightGBM model from text file."""
        import lightgbm as lgb
        booster = lgb.Booster(model_file=path)
        self.model = lgb.LGBMRanker(**self.params)
        self.model._Booster = booster
        self._is_fitted = True
        logger.info(f"Model loaded from {path}")
