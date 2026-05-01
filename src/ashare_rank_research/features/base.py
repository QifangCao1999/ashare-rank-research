"""Base classes and helpers for feature computation.

P0 RULES:
  - All rolling features use only data at or before trade_date T.
  - No center=True in rolling.
  - No shift in wrong direction (shift must be >= 0 for look-back).
  - T-day open/high/low/close/volume/amount/daily_basic are available
    (data is known after T close).
  - forward_return_1o_5c MUST NOT appear in the feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureMeta:
    """Metadata about a single feature, for feature_metadata.json."""

    feature_name: str
    source_table: str  # "daily", "daily_basic", "adj_factor", "stock_basic"
    lookback_window: int  # 0 means point-in-time (no lookback)
    max_required_date_relative_to_T: int  # must be <= 0 (0 = T itself)
    requires_fit: bool  # True if needs train-only fitting
    historical_caliber_risk: bool  # True if may have historical caliber issues


def prepare_adjusted_prices(
    daily: pd.DataFrame,
    adj_factor: pd.DataFrame,
) -> pd.DataFrame:
    """Merge daily with adj_factor and compute adjusted OHLC prices.

    adjusted_open  = open  * adj_factor
    adjusted_high  = high  * adj_factor
    adjusted_low   = low   * adj_factor
    adjusted_close = close * adj_factor

    Volume/amount/pre_close kept in original caliber.
    """
    merged = daily.merge(
        adj_factor[["ts_code", "trade_date", "adj_factor"]],
        on=["ts_code", "trade_date"],
        how="left",
    )
    # Fill missing adj_factor with 1.0 (conservative)
    merged["adj_factor"] = merged["adj_factor"].fillna(1.0)

    merged["adjusted_open"] = merged["open"] * merged["adj_factor"]
    merged["adjusted_high"] = merged["high"] * merged["adj_factor"]
    merged["adjusted_low"] = merged["low"] * merged["adj_factor"]
    merged["adjusted_close"] = merged["close"] * merged["adj_factor"]

    return merged


def safe_rolling(
    series: pd.Series,
    window: int,
    func: str = "mean",
    min_periods: int | None = None,
) -> pd.Series:
    """Apply a rolling function with center=False (mandatory).

    Never uses center=True.  min_periods defaults to window.
    """
    if min_periods is None:
        min_periods = window
    roller = series.rolling(window=window, min_periods=min_periods, center=False)
    return getattr(roller, func)()
