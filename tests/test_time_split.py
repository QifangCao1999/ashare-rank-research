"""tests/test_time_split.py — Batch 2 time-based splitting tests.

Coverage:
  ✓ Fixed time split with configured dates
  ✓ Auto time split when data doesn't span configured dates
  ✓ No random split
  ✓ No date overlap
  ✓ Chronological order
  ✓ Proportional split respects ratios
  ✓ Error on too few dates
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.dataset.splitter import SplitResult, auto_time_split, time_split


@pytest.fixture
def sample_dataset() -> pd.DataFrame:
    """Dataset spanning 2020-01 to 2024-06, ~100 business days per year."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", "2024-06-28").strftime("%Y%m%d").tolist()
    stocks = ["A.SH", "B.SH", "C.SH"]
    rows = []
    for d in dates:
        for ts in stocks:
            rows.append({
                "ts_code": ts,
                "trade_date": d,
                "feature_1": rng.normal(),
                "feature_2": rng.normal(),
                "label_quantile": rng.integers(0, 5),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def small_dataset() -> pd.DataFrame:
    """Small dataset for auto-split testing."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=30).strftime("%Y%m%d").tolist()
    rows = []
    for d in dates:
        for ts in ["A.SH", "B.SH"]:
            rows.append({"ts_code": ts, "trade_date": d, "feature_1": rng.normal()})
    return pd.DataFrame(rows)


class TestFixedTimeSplit:
    """Test fixed time split with explicit dates."""

    def test_basic_split(self, sample_dataset: pd.DataFrame):
        split = time_split(
            sample_dataset,
            train_end="20201231",
            valid_start="20210101",
            valid_end="20221231",
            test_start="20230101",
        )
        assert len(split.train) > 0
        assert len(split.valid) > 0
        assert len(split.test) > 0

    def test_no_overlap(self, sample_dataset: pd.DataFrame):
        split = time_split(
            sample_dataset,
            train_end="20201231",
            valid_start="20210101",
            valid_end="20221231",
            test_start="20230101",
        )
        train_d = set(split.train["trade_date"])
        valid_d = set(split.valid["trade_date"])
        test_d = set(split.test["trade_date"])
        assert len(train_d & valid_d) == 0
        assert len(valid_d & test_d) == 0
        assert len(train_d & test_d) == 0

    def test_chronological(self, sample_dataset: pd.DataFrame):
        split = time_split(
            sample_dataset,
            train_end="20201231",
            valid_start="20210101",
            valid_end="20221231",
            test_start="20230101",
        )
        assert max(split.train["trade_date"]) <= "20201231"
        assert min(split.valid["trade_date"]) >= "20210101"
        assert max(split.valid["trade_date"]) <= "20221231"
        assert min(split.test["trade_date"]) >= "20230101"

    def test_split_info_correct(self, sample_dataset: pd.DataFrame):
        split = time_split(
            sample_dataset,
            train_end="20201231",
            valid_start="20210101",
            valid_end="20221231",
            test_start="20230101",
        )
        info = split.split_info
        assert info["auto_split"] is False
        assert info["train_rows"] == len(split.train)
        assert info["valid_rows"] == len(split.valid)
        assert info["test_rows"] == len(split.test)

    def test_date_formats_accepted(self, sample_dataset: pd.DataFrame):
        """Both YYYYMMDD and YYYY-MM-DD should work."""
        split = time_split(
            sample_dataset,
            train_end="2020-12-31",
            valid_start="2021-01-01",
            valid_end="2022-12-31",
            test_start="2023-01-01",
        )
        assert len(split.train) > 0

    def test_overlap_raises_error(self):
        """Overlapping dates must raise ValueError."""
        df = pd.DataFrame({
            "trade_date": ["20210101", "20210102", "20210103"],
            "x": [1, 2, 3],
        })
        with pytest.raises(ValueError, match="overlap"):
            time_split(df, "20210102", "20210101", "20210102", "20210103")


class TestAutoTimeSplit:
    """Test auto time split for small datasets."""

    def test_auto_split_produces_3_partitions(self, small_dataset: pd.DataFrame):
        split = auto_time_split(small_dataset)
        assert len(split.train) > 0
        assert len(split.valid) > 0
        assert len(split.test) > 0

    def test_auto_split_no_overlap(self, small_dataset: pd.DataFrame):
        split = auto_time_split(small_dataset)
        train_d = set(split.train["trade_date"])
        valid_d = set(split.valid["trade_date"])
        test_d = set(split.test["trade_date"])
        assert len(train_d & valid_d) == 0
        assert len(valid_d & test_d) == 0

    def test_auto_split_chronological(self, small_dataset: pd.DataFrame):
        split = auto_time_split(small_dataset)
        assert max(split.train["trade_date"]) < min(split.valid["trade_date"])
        assert max(split.valid["trade_date"]) < min(split.test["trade_date"])

    def test_auto_split_is_deterministic(self, small_dataset: pd.DataFrame):
        split1 = auto_time_split(small_dataset)
        split2 = auto_time_split(small_dataset)
        assert set(split1.train["trade_date"]) == set(split2.train["trade_date"])

    def test_auto_split_marks_info(self, small_dataset: pd.DataFrame):
        split = auto_time_split(small_dataset)
        assert split.split_info["auto_split"] is True

    def test_too_few_dates_raises(self):
        df = pd.DataFrame({
            "trade_date": ["20240101", "20240102"],
            "x": [1, 2],
        })
        with pytest.raises(ValueError, match="Too few dates"):
            auto_time_split(df)

    def test_custom_ratios(self, small_dataset: pd.DataFrame):
        split = auto_time_split(small_dataset, train_ratio=0.5, valid_ratio=0.3)
        total = len(split.train) + len(split.valid) + len(split.test)
        assert total == len(small_dataset)
        # Train should be roughly 50% of dates
        unique_dates = sorted(small_dataset["trade_date"].unique())
        n = len(unique_dates)
        train_dates = split.train["trade_date"].nunique()
        assert train_dates >= n * 0.3  # some tolerance
        assert train_dates <= n * 0.7
