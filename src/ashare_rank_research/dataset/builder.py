"""Dataset builder — merge universe + features + labels into training dataset.

The builder:
  1. Joins universe (trade_date, ts_code) with feature matrix.
  2. Joins with ranking labels (label_quantile, forward_return_1o_5c, etc.).
  3. Applies time split.
  4. Optionally applies train-only processors.

forward_return_1o_5c is kept for evaluation only — NEVER as a model feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.dataset.processors import TrainOnlyProcessor
from ashare_rank_research.dataset.splitter import SplitResult, auto_time_split, time_split
from ashare_rank_research.features.pipeline import get_feature_columns
from ashare_rank_research.features.base import FeatureMeta
from ashare_rank_research.utils.io import ensure_dir, load_parquet, save_parquet
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def compute_latest_valid_label_date(
    dataset: pd.DataFrame,
    label_col: str = "label_quantile",
    date_col: str = "trade_date",
) -> str | None:
    """Return the last trade_date where at least one row has a non-NaN label.

    This is used to truncate tail rows whose forward-return horizon extends
    beyond the raw data boundary, producing NaN labels that would pollute
    evaluation and backtest.

    Returns None if the label column is entirely NaN or missing.
    """
    if label_col not in dataset.columns:
        return None
    valid = dataset.loc[dataset[label_col].notna(), date_col]
    if valid.empty:
        return None
    return str(valid.astype(str).max())


def build_dataset(
    universe: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.DataFrame,
    feature_metadata: list[FeatureMeta],
    time_split_cfg: dict[str, Any],
    processor_cfg: dict[str, Any] | None = None,
) -> tuple[SplitResult, TrainOnlyProcessor | None, list[str]]:
    """Build the full training dataset.

    Parameters
    ----------
    universe : DataFrame
        Universe table with (trade_date, ts_code, ...).
    features : DataFrame
        Feature matrix with (ts_code, trade_date, feature_1, ...).
    labels : DataFrame
        Ranking labels with (ts_code, trade_date, label_quantile,
        forward_return_1o_5c, label_rank_pct, group_id, group_size).
    feature_metadata : list[FeatureMeta]
        Metadata about features.
    time_split_cfg : dict
        Config with train_end, valid_start, valid_end, test_start.
    processor_cfg : dict, optional
        Processor config with impute_strategy, scale_strategy, category_cols.

    Returns
    -------
    (split_result, processor, feature_col_names)
    """
    # 1. Merge universe with features (inner join — only universe stocks)
    dataset = universe[["trade_date", "ts_code"]].merge(
        features,
        on=["ts_code", "trade_date"],
        how="inner",
    )
    logger.info(f"Universe × Features: {len(dataset)} rows.")

    # 2. Merge with labels
    label_cols = ["ts_code", "trade_date"]
    for c in ["label_quantile", "label_rank_pct", "forward_return_1o_5c", "group_id", "group_size"]:
        if c in labels.columns:
            label_cols.append(c)

    dataset = dataset.merge(
        labels[label_cols],
        on=["ts_code", "trade_date"],
        how="left",
    )
    logger.info(f"After label merge: {len(dataset)} rows, "
                f"{dataset['label_quantile'].notna().sum()} with labels.")

    # 2b. Truncate to latest_valid_label_date — remove tail rows with
    #     missing labels caused by forward-return horizon exceeding data range.
    latest_valid_label_date = compute_latest_valid_label_date(dataset)
    if latest_valid_label_date is not None:
        before_len = len(dataset)
        dataset = dataset.loc[
            dataset["trade_date"].astype(str) <= str(latest_valid_label_date)
        ].copy()
        dropped = before_len - len(dataset)
        if dropped > 0:
            logger.info(
                f"Label truncation: dropped {dropped} rows after {latest_valid_label_date} "
                f"(no valid forward_return labels beyond this date)."
            )
        logger.info(f"latest_valid_label_date = {latest_valid_label_date}")

    # 3. Get feature column names (exclude category columns for now)
    feature_cols = get_feature_columns(feature_metadata)

    # 4. Time split
    try:
        split = time_split(
            dataset,
            train_end=time_split_cfg.get("train_end", "20201231"),
            valid_start=time_split_cfg.get("valid_start", "20210101"),
            valid_end=time_split_cfg.get("valid_end", "20221231"),
            test_start=time_split_cfg.get("test_start", "20230101"),
        )
    except ValueError:
        # Data doesn't span the configured dates — auto-split
        logger.warning("Configured split dates don't cover data range. Using auto_time_split.")
        split = auto_time_split(dataset)

    # Check if any split is empty and use auto-split as fallback
    if len(split.train) == 0 or len(split.valid) == 0 or len(split.test) == 0:
        logger.warning(
            f"Split has empty partition (train={len(split.train)}, "
            f"valid={len(split.valid)}, test={len(split.test)}). "
            "Falling back to auto_time_split."
        )
        split = auto_time_split(dataset)

    # Record latest_valid_label_date in split_info for downstream consumers
    if latest_valid_label_date is not None:
        split.split_info["latest_valid_label_date"] = latest_valid_label_date

    # 5. Optional processor (fit on train only)
    processor = None
    if processor_cfg:
        category_cols = processor_cfg.get("category_cols", [])
        # Only include features that actually exist in dataset
        valid_feature_cols = [c for c in feature_cols if c in dataset.columns]

        processor = TrainOnlyProcessor(
            feature_cols=valid_feature_cols,
            impute_strategy=processor_cfg.get("impute_strategy", "none"),
            scale_strategy=processor_cfg.get("scale_strategy", "none"),
            category_cols=category_cols,
        )
        processor.fit(split.train)  # FIT ON TRAIN ONLY
        split.train = processor.transform(split.train)
        split.valid = processor.transform(split.valid)
        split.test = processor.transform(split.test)

    return split, processor, feature_cols
