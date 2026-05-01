"""Train-only processors — fit on train, transform valid/test.

P0 RULES:
  - All processors that need fitting MUST be fit on train ONLY.
  - Transform valid/test WITHOUT updating fitted parameters.
  - Cross-sectional standardization per-trade_date is allowed within
    each date's pool, but must NOT use future dates.
  - Category encoders must handle unseen categories in valid/test safely.

Design decisions:
  - LightGBM natively handles NaN, so we prefer MINIMAL imputation.
  - Default strategy: leave NaN for tree models; optionally provide
    cross-sectional median fill or train-median fill.
  - Processor state is serializable via joblib.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ProcessorState:
    """Serializable state from train-only fitting."""

    # Per-feature train statistics
    train_medians: dict[str, float] = field(default_factory=dict)
    train_means: dict[str, float] = field(default_factory=dict)
    train_stds: dict[str, float] = field(default_factory=dict)

    # Category encoder: feature_name → {category: int}
    category_maps: dict[str, dict[str, int]] = field(default_factory=dict)

    # Metadata
    feature_cols: list[str] = field(default_factory=list)
    fitted: bool = False


class TrainOnlyProcessor:
    """Processor that fits statistics on train, transforms all splits.

    Usage::

        proc = TrainOnlyProcessor(feature_cols=["ret_1d", "ret_5d", ...])
        proc.fit(train_df)
        train_processed = proc.transform(train_df)
        valid_processed = proc.transform(valid_df)
        test_processed  = proc.transform(test_df)
        proc.save("processor_state.joblib")
    """

    def __init__(
        self,
        feature_cols: list[str],
        impute_strategy: str = "none",  # "none" | "train_median" | "cross_sectional_median"
        scale_strategy: str = "none",   # "none" | "train_zscore"
        category_cols: list[str] | None = None,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.impute_strategy = impute_strategy
        self.scale_strategy = scale_strategy
        self.category_cols = list(category_cols) if category_cols else []
        self._state = ProcessorState(feature_cols=self.feature_cols)

    @property
    def is_fitted(self) -> bool:
        return self._state.fitted

    def fit(self, train_df: pd.DataFrame) -> "TrainOnlyProcessor":
        """Fit on training data ONLY. Must not be called on valid/test.

        Computes train-set statistics for imputation and scaling.
        """
        logger.info(f"Fitting processor on train set ({len(train_df)} rows, "
                     f"{len(self.feature_cols)} features).")

        for col in self.feature_cols:
            if col in train_df.columns:
                series = train_df[col].dropna()
                self._state.train_medians[col] = float(series.median()) if len(series) > 0 else 0.0
                self._state.train_means[col] = float(series.mean()) if len(series) > 0 else 0.0
                self._state.train_stds[col] = float(series.std()) if len(series) > 0 else 1.0

        # Category encoding
        for col in self.category_cols:
            if col in train_df.columns:
                categories = sorted(train_df[col].dropna().unique())
                self._state.category_maps[col] = {cat: i for i, cat in enumerate(categories)}
                logger.info(f"Category encoder '{col}': {len(categories)} categories.")

        self._state.fitted = True
        logger.info("Processor fitted.")
        return self

    def transform(
        self,
        df: pd.DataFrame,
        date_col: str = "trade_date",
    ) -> pd.DataFrame:
        """Transform using ONLY the statistics from fit().

        Does NOT update any fitted parameters.
        """
        if not self._state.fitted:
            raise RuntimeError("Processor not fitted. Call .fit(train_df) first.")

        result = df.copy()

        # Imputation
        if self.impute_strategy == "train_median":
            for col in self.feature_cols:
                if col in result.columns and col in self._state.train_medians:
                    result[col] = result[col].fillna(self._state.train_medians[col])

        elif self.impute_strategy == "cross_sectional_median":
            # Per-date median fill (no future leakage — each date is independent)
            for col in self.feature_cols:
                if col in result.columns:
                    result[col] = result.groupby(date_col)[col].transform(
                        lambda x: x.fillna(x.median())
                    )

        # Scaling
        if self.scale_strategy == "train_zscore":
            for col in self.feature_cols:
                if col in result.columns:
                    mean = self._state.train_means.get(col, 0.0)
                    std = self._state.train_stds.get(col, 1.0)
                    if std == 0 or np.isnan(std):
                        std = 1.0
                    result[col] = (result[col] - mean) / std

        # Category encoding
        for col in self.category_cols:
            if col in result.columns and col in self._state.category_maps:
                cat_map = self._state.category_maps[col]
                # Unknown categories → -1 (safe handling)
                result[f"{col}_encoded"] = result[col].map(cat_map).fillna(-1).astype(int)

        return result

    def save(self, path: str | Path) -> Path:
        """Save processor state to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._state, p)
        logger.info(f"Processor state saved: {p}")
        return p

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "TrainOnlyProcessor":
        """Load a previously fitted processor."""
        state = joblib.load(path)
        proc = cls(feature_cols=state.feature_cols, **kwargs)
        proc._state = state
        logger.info(f"Processor state loaded from {path}")
        return proc

    def get_state(self) -> ProcessorState:
        """Return the internal state (for inspection / testing)."""
        return self._state
