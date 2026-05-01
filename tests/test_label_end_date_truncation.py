"""Tests for P0 fix — label tail truncation.

Verifies that:
  1. compute_latest_valid_label_date correctly identifies the last date
     with non-NaN label_quantile.
  2. build_dataset truncates the dataset at latest_valid_label_date.
  3. No rows with missing labels leak into train/valid/test from the tail.
  4. split_info records latest_valid_label_date.
  5. Edge cases: all NaN labels, no truncation needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.dataset.builder import (
    build_dataset,
    compute_latest_valid_label_date,
)
from ashare_rank_research.features.base import FeatureMeta


# ── Fixtures ──────────────────────────────────────────────────────────────


def _make_universe(dates: list[str], stocks: list[str]) -> pd.DataFrame:
    rows = [{"trade_date": d, "ts_code": s} for d in dates for s in stocks]
    return pd.DataFrame(rows)


def _make_features(dates: list[str], stocks: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for d in dates:
        for s in stocks:
            rows.append({
                "trade_date": d,
                "ts_code": s,
                "feat_a": rng.normal(0, 1),
                "feat_b": rng.normal(0, 1),
            })
    return pd.DataFrame(rows)


def _make_labels(
    dates: list[str],
    stocks: list[str],
    nan_after: str | None = None,
) -> pd.DataFrame:
    """Build ranking labels. If nan_after is set, dates > nan_after get NaN labels."""
    rng = np.random.default_rng(42)
    rows = []
    for d in dates:
        for s in stocks:
            if nan_after and d > nan_after:
                lq = np.nan
                fwd = np.nan
            else:
                lq = rng.integers(0, 5)
                fwd = rng.normal(0, 0.05)
            rows.append({
                "trade_date": d,
                "ts_code": s,
                "label_quantile": lq,
                "forward_return_1o_5c": fwd,
                "label_rank_pct": rng.random() if not (nan_after and d > nan_after) else np.nan,
                "group_id": d,
                "group_size": len(stocks),
            })
    return pd.DataFrame(rows)


def _feature_metadata() -> list[FeatureMeta]:
    return [
        FeatureMeta(
            feature_name="feat_a", source_table="daily",
            lookback_window=0, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ),
        FeatureMeta(
            feature_name="feat_b", source_table="daily",
            lookback_window=0, max_required_date_relative_to_T=0,
            requires_fit=False, historical_caliber_risk=False,
        ),
    ]


# ── Tests for compute_latest_valid_label_date ─────────────────────────────


class TestComputeLatestValidLabelDate:

    def test_identifies_last_valid_date(self):
        dates = ["20240101", "20240102", "20240103", "20240104", "20240105"]
        stocks = ["A.SH"]
        df = _make_labels(dates, stocks, nan_after="20240103")
        # Merge into a dataset-like DF
        result = compute_latest_valid_label_date(df)
        assert result == "20240103"

    def test_all_valid_returns_last_date(self):
        dates = ["20240101", "20240102", "20240103"]
        stocks = ["A.SH"]
        df = _make_labels(dates, stocks, nan_after=None)
        result = compute_latest_valid_label_date(df)
        assert result == "20240103"

    def test_all_nan_returns_none(self):
        df = pd.DataFrame({
            "trade_date": ["20240101", "20240102"],
            "ts_code": ["A.SH", "A.SH"],
            "label_quantile": [np.nan, np.nan],
        })
        result = compute_latest_valid_label_date(df)
        assert result is None

    def test_missing_column_returns_none(self):
        df = pd.DataFrame({
            "trade_date": ["20240101"],
            "ts_code": ["A.SH"],
        })
        result = compute_latest_valid_label_date(df)
        assert result is None


# ── Tests for build_dataset truncation ─────────────────────────────────


class TestBuildDatasetTruncation:

    def test_tail_rows_dropped(self):
        """Rows after latest_valid_label_date should be dropped from all splits."""
        dates = [f"202401{d:02d}" for d in range(2, 22)]  # 20 dates
        stocks = ["A.SH", "B.SH"]
        nan_after = "20240117"  # Last 4 dates (18,19,20,21) have NaN labels

        universe = _make_universe(dates, stocks)
        features = _make_features(dates, stocks)
        labels = _make_labels(dates, stocks, nan_after=nan_after)
        meta = _feature_metadata()

        split, _, _ = build_dataset(
            universe=universe,
            features=features,
            labels=labels,
            feature_metadata=meta,
            time_split_cfg={},  # auto-split
        )

        # All dates in all splits should be <= nan_after
        all_dates = pd.concat([split.train, split.valid, split.test])["trade_date"].astype(str)
        assert all_dates.max() <= nan_after, \
            f"Found date {all_dates.max()} > {nan_after} — truncation failed"

    def test_no_truncation_when_all_valid(self):
        """When all labels are valid, no rows should be dropped."""
        dates = [f"202401{d:02d}" for d in range(2, 12)]  # 10 dates
        stocks = ["A.SH"]

        universe = _make_universe(dates, stocks)
        features = _make_features(dates, stocks)
        labels = _make_labels(dates, stocks, nan_after=None)
        meta = _feature_metadata()

        split, _, _ = build_dataset(
            universe=universe,
            features=features,
            labels=labels,
            feature_metadata=meta,
            time_split_cfg={},
        )

        total_rows = len(split.train) + len(split.valid) + len(split.test)
        assert total_rows == len(dates) * len(stocks)

    def test_latest_valid_label_date_in_split_info(self):
        """split_info should record latest_valid_label_date."""
        dates = [f"202401{d:02d}" for d in range(2, 12)]
        stocks = ["A.SH"]

        universe = _make_universe(dates, stocks)
        features = _make_features(dates, stocks)
        labels = _make_labels(dates, stocks, nan_after="20240108")
        meta = _feature_metadata()

        split, _, _ = build_dataset(
            universe=universe,
            features=features,
            labels=labels,
            feature_metadata=meta,
            time_split_cfg={},
        )

        assert "latest_valid_label_date" in split.split_info
        assert split.split_info["latest_valid_label_date"] == "20240108"

    def test_test_set_has_no_nan_labels_from_tail(self):
        """After truncation, test set should not contain tail NaN-label rows."""
        dates = [f"202401{d:02d}" for d in range(2, 22)]
        stocks = ["A.SH", "B.SH", "C.SH"]
        nan_after = "20240117"

        universe = _make_universe(dates, stocks)
        features = _make_features(dates, stocks)
        labels = _make_labels(dates, stocks, nan_after=nan_after)
        meta = _feature_metadata()

        split, _, _ = build_dataset(
            universe=universe,
            features=features,
            labels=labels,
            feature_metadata=meta,
            time_split_cfg={},
        )

        # All test rows should have a date <= nan_after
        test_dates = split.test["trade_date"].astype(str).unique()
        for d in test_dates:
            assert d <= nan_after, f"Test set contains truncated date {d}"
