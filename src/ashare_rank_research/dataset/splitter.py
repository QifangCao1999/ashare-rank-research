"""Time-based dataset splitter.

P0 RULES:
  - No random splits. Train/valid/test must be separated by time boundaries.
  - Train < valid < test in chronological order.
  - No date overlap between splits.

If data is insufficient for the configured split, auto-splits by proportional
time ranges while preserving chronological order, and logs a warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SplitResult:
    """Result of time-based splitting."""

    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    split_info: dict[str, Any]


def time_split(
    df: pd.DataFrame,
    train_end: str,
    valid_start: str,
    valid_end: str,
    test_start: str,
    date_col: str = "trade_date",
) -> SplitResult:
    """Split DataFrame by time boundaries.

    Parameters
    ----------
    df : DataFrame with a date column.
    train_end : str (YYYYMMDD or YYYY-MM-DD) — last date in train (inclusive).
    valid_start, valid_end : str — valid period boundaries (inclusive).
    test_start : str — first date in test (inclusive).

    Returns
    -------
    SplitResult with train, valid, test DataFrames and metadata.
    """
    # Normalize date format
    train_end = train_end.replace("-", "")
    valid_start = valid_start.replace("-", "")
    valid_end = valid_end.replace("-", "")
    test_start = test_start.replace("-", "")

    dates = df[date_col].astype(str)

    train = df[dates <= train_end].copy()
    valid = df[(dates >= valid_start) & (dates <= valid_end)].copy()
    test = df[dates >= test_start].copy()

    # Verify no overlap
    train_dates = set(train[date_col].unique())
    valid_dates = set(valid[date_col].unique())
    test_dates = set(test[date_col].unique())

    overlap_tv = train_dates & valid_dates
    overlap_vt = valid_dates & test_dates
    overlap_tt = train_dates & test_dates

    if overlap_tv or overlap_vt or overlap_tt:
        raise ValueError(
            f"P0 VIOLATION: Date overlap between splits! "
            f"train∩valid={len(overlap_tv)}, valid∩test={len(overlap_vt)}, "
            f"train∩test={len(overlap_tt)}"
        )

    split_info = {
        "train_end": train_end,
        "valid_start": valid_start,
        "valid_end": valid_end,
        "test_start": test_start,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "test_rows": len(test),
        "train_dates": len(train_dates),
        "valid_dates": len(valid_dates),
        "test_dates": len(test_dates),
        "auto_split": False,
    }

    logger.info(
        f"Time split: train={len(train)} ({len(train_dates)} dates, ≤{train_end}), "
        f"valid={len(valid)} ({len(valid_dates)} dates, {valid_start}–{valid_end}), "
        f"test={len(test)} ({len(test_dates)} dates, ≥{test_start})"
    )

    return SplitResult(train=train, valid=valid, test=test, split_info=split_info)


def auto_time_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    valid_ratio: float = 0.2,
    date_col: str = "trade_date",
) -> SplitResult:
    """Auto-split when configured dates don't match data range.

    Splits unique dates into train/valid/test by proportional time ranges.
    test_ratio = 1 - train_ratio - valid_ratio.

    P0: No random split. Always chronological.
    """
    unique_dates = sorted(df[date_col].unique())
    n = len(unique_dates)

    if n < 3:
        raise ValueError(f"Too few dates ({n}) for time split. Need at least 3.")

    train_end_idx = int(n * train_ratio)
    valid_end_idx = int(n * (train_ratio + valid_ratio))

    # Ensure at least 1 date in each split
    train_end_idx = max(1, min(train_end_idx, n - 2))
    valid_end_idx = max(train_end_idx + 1, min(valid_end_idx, n - 1))

    train_end = unique_dates[train_end_idx - 1]
    valid_start = unique_dates[train_end_idx]
    valid_end = unique_dates[valid_end_idx - 1]
    test_start = unique_dates[valid_end_idx]

    logger.warning(
        f"⚠️ Auto time split (data insufficient for configured split): "
        f"train ≤ {train_end}, valid {valid_start}–{valid_end}, "
        f"test ≥ {test_start}"
    )

    result = time_split(df, train_end, valid_start, valid_end, test_start, date_col)
    result.split_info["auto_split"] = True
    result.split_info["train_ratio"] = train_ratio
    result.split_info["valid_ratio"] = valid_ratio

    return result
