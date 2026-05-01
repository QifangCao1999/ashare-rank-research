"""Test forward return label generation (Batch 1A).

Mandatory test cases:
  1. Toy example: T=2024-01-02, entry=2024-01-03, exit=2024-01-09
     entry open=10, entry adj=2, exit close=12, exit adj=2.5
     → forward_return_1o_5c = 12*2.5 / (10*2) - 1 = 0.5
  2. Entry open missing → label NaN
  3. Exit close missing → label NaN
  4. Weekends (natural days) are NOT misused as trading days
  5. Ranking labels: label_quantile direction, group_size, group_id
"""

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.labels.forward_return import compute_forward_returns
from ashare_rank_research.labels.ranking import build_ranking_labels

# ── Toy trading calendar ───────────────────────────────────────────────
# Trading days: 2024-01-02(Tue), 03(Wed), 04(Thu), 05(Fri), 08(Mon), 09(Tue)
# Non-trading: 2024-01-01(Mon holiday), 06(Sat), 07(Sun)

TOY_CAL = pd.DataFrame({
    "cal_date": [
        "20240101", "20240102", "20240103", "20240104", "20240105",
        "20240106", "20240107", "20240108", "20240109", "20240110",
    ],
    "is_open": [
        0,  # 01 Mon holiday
        1,  # 02 Tue ★
        1,  # 03 Wed ★
        1,  # 04 Thu ★
        1,  # 05 Fri ★
        0,  # 06 Sat
        0,  # 07 Sun
        1,  # 08 Mon ★
        1,  # 09 Tue ★
        1,  # 10 Wed ★
    ],
    "exchange": "SSE",
    "pretrade_date": [None, None, "20240102", "20240103", "20240104",
                      "20240105", "20240105", "20240105", "20240108", "20240109"],
})


@pytest.fixture
def toy_calendar():
    return TradingCalendar(TOY_CAL)


# ── Calendar unit tests ────────────────────────────────────────────────


class TestTradingCalendar:
    def test_trading_days_list(self, toy_calendar):
        tds = toy_calendar.trading_days
        assert tds == ["20240102", "20240103", "20240104", "20240105", "20240108", "20240109", "20240110"]

    def test_offset_t_plus_1(self, toy_calendar):
        """T=20240102 → T+1 = 20240103"""
        assert toy_calendar.offset_trading_day("20240102", 1) == "20240103"

    def test_offset_t_plus_5(self, toy_calendar):
        """T=20240102 → T+5 = 20240109 (skips weekend)"""
        assert toy_calendar.offset_trading_day("20240102", 5) == "20240109"

    def test_weekend_not_trading(self, toy_calendar):
        assert not toy_calendar.is_trading_day("20240106")
        assert not toy_calendar.is_trading_day("20240107")

    def test_holiday_not_trading(self, toy_calendar):
        assert not toy_calendar.is_trading_day("20240101")

    def test_offset_from_friday(self, toy_calendar):
        """T=20240105 (Fri) → T+1 = 20240108 (Mon), NOT 20240106 (Sat)"""
        assert toy_calendar.offset_trading_day("20240105", 1) == "20240108"


# ── Toy label exact-value test ─────────────────────────────────────────


class TestToyForwardReturn:
    """The mandatory toy example from the spec.

    T=2024-01-02, entry=2024-01-03, exit=2024-01-09
    entry open=10, entry adj_factor=2
    exit close=12, exit adj_factor=2.5
    forward_return_1o_5c = 12 * 2.5 / (10 * 2) - 1 = 0.5
    """

    @pytest.fixture
    def toy_data(self, toy_calendar):
        """Minimal daily + adj_factor for the toy example."""
        daily = pd.DataFrame([
            # T=20240102 (signal date)
            {"ts_code": "000001.SZ", "trade_date": "20240102",
             "open": 9.5, "high": 10.0, "low": 9.0, "close": 9.8,
             "pre_close": 9.5, "change": 0.3, "pct_chg": 3.16, "vol": 10000, "amount": 100000},
            # Entry date: 20240103 (T+1)
            {"ts_code": "000001.SZ", "trade_date": "20240103",
             "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
             "pre_close": 9.8, "change": 0.4, "pct_chg": 4.08, "vol": 12000, "amount": 120000},
            # Fill in intermediate days
            {"ts_code": "000001.SZ", "trade_date": "20240104",
             "open": 10.2, "high": 10.6, "low": 10.0, "close": 10.4,
             "pre_close": 10.2, "change": 0.2, "pct_chg": 1.96, "vol": 11000, "amount": 110000},
            {"ts_code": "000001.SZ", "trade_date": "20240105",
             "open": 10.4, "high": 10.8, "low": 10.2, "close": 10.6,
             "pre_close": 10.4, "change": 0.2, "pct_chg": 1.92, "vol": 13000, "amount": 130000},
            {"ts_code": "000001.SZ", "trade_date": "20240108",
             "open": 10.6, "high": 11.0, "low": 10.4, "close": 10.8,
             "pre_close": 10.6, "change": 0.2, "pct_chg": 1.89, "vol": 14000, "amount": 140000},
            # Exit date: 20240109 (T+5)
            {"ts_code": "000001.SZ", "trade_date": "20240109",
             "open": 10.8, "high": 12.5, "low": 10.6, "close": 12.0,
             "pre_close": 10.8, "change": 1.2, "pct_chg": 11.11, "vol": 20000, "amount": 200000},
        ])

        adj_factor = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": "20240102", "adj_factor": 2.0},
            {"ts_code": "000001.SZ", "trade_date": "20240103", "adj_factor": 2.0},
            {"ts_code": "000001.SZ", "trade_date": "20240104", "adj_factor": 2.0},
            {"ts_code": "000001.SZ", "trade_date": "20240105", "adj_factor": 2.0},
            {"ts_code": "000001.SZ", "trade_date": "20240108", "adj_factor": 2.0},
            {"ts_code": "000001.SZ", "trade_date": "20240109", "adj_factor": 2.5},
        ])

        return daily, adj_factor

    def test_exact_forward_return(self, toy_calendar, toy_data):
        """forward_return_1o_5c = 12 * 2.5 / (10 * 2) - 1 = 0.5"""
        daily, adj = toy_data
        result = compute_forward_returns(daily, adj, toy_calendar, entry_offset=1, exit_offset=5)

        # Find T=20240102
        row = result[result["trade_date"] == "20240102"]
        assert len(row) == 1, f"Expected 1 row for T=20240102, got {len(row)}"

        fwd = row.iloc[0]["forward_return_1o_5c"]
        assert fwd is not None and not pd.isna(fwd), "forward_return should not be NaN"

        # Exact check: 12 * 2.5 / (10 * 2) - 1 = 30/20 - 1 = 0.5
        assert abs(fwd - 0.5) < 1e-10, f"Expected 0.5, got {fwd}"

    def test_entry_date_is_t_plus_1(self, toy_calendar, toy_data):
        daily, adj = toy_data
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"].iloc[0]
        assert row["entry_date"] == "20240103"

    def test_exit_date_is_t_plus_5(self, toy_calendar, toy_data):
        daily, adj = toy_data
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"].iloc[0]
        assert row["exit_date"] == "20240109"

    def test_uses_entry_open(self, toy_calendar, toy_data):
        daily, adj = toy_data
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"].iloc[0]
        assert row["entry_open"] == 10.0

    def test_uses_exit_close(self, toy_calendar, toy_data):
        daily, adj = toy_data
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"].iloc[0]
        assert row["exit_close"] == 12.0

    def test_uses_adj_factor(self, toy_calendar, toy_data):
        daily, adj = toy_data
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"].iloc[0]
        assert row["entry_adj_factor"] == 2.0
        assert row["exit_adj_factor"] == 2.5


# ── Missing data tests ─────────────────────────────────────────────────


class TestMissingData:
    @pytest.fixture
    def data_with_missing_open(self, toy_calendar):
        """Entry open is NaN → label must be NaN."""
        daily = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": "20240102",
             "open": 9.5, "high": 10.0, "low": 9.0, "close": 9.8,
             "pre_close": 9.5, "change": 0.3, "pct_chg": 3.16, "vol": 10000, "amount": 100000},
            # Entry: open is NaN
            {"ts_code": "000001.SZ", "trade_date": "20240103",
             "open": np.nan, "high": 10.5, "low": 9.8, "close": 10.2,
             "pre_close": 9.8, "change": 0.4, "pct_chg": 4.08, "vol": 12000, "amount": 120000},
            {"ts_code": "000001.SZ", "trade_date": "20240104",
             "open": 10.2, "high": 10.6, "low": 10.0, "close": 10.4,
             "pre_close": 10.2, "change": 0.2, "pct_chg": 1.96, "vol": 11000, "amount": 110000},
            {"ts_code": "000001.SZ", "trade_date": "20240105",
             "open": 10.4, "high": 10.8, "low": 10.2, "close": 10.6,
             "pre_close": 10.4, "change": 0.2, "pct_chg": 1.92, "vol": 13000, "amount": 130000},
            {"ts_code": "000001.SZ", "trade_date": "20240108",
             "open": 10.6, "high": 11.0, "low": 10.4, "close": 10.8,
             "pre_close": 10.6, "change": 0.2, "pct_chg": 1.89, "vol": 14000, "amount": 140000},
            {"ts_code": "000001.SZ", "trade_date": "20240109",
             "open": 10.8, "high": 12.5, "low": 10.6, "close": 12.0,
             "pre_close": 10.8, "change": 1.2, "pct_chg": 11.11, "vol": 20000, "amount": 200000},
        ])
        adj = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": d, "adj_factor": 1.0}
            for d in ["20240102", "20240103", "20240104", "20240105", "20240108", "20240109"]
        ])
        return daily, adj

    def test_missing_entry_open_gives_nan(self, toy_calendar, data_with_missing_open):
        daily, adj = data_with_missing_open
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"]
        assert len(row) == 1
        assert pd.isna(row.iloc[0]["forward_return_1o_5c"]), (
            "forward_return should be NaN when entry open is missing"
        )

    @pytest.fixture
    def data_with_missing_close(self, toy_calendar):
        """Exit close is NaN → label must be NaN."""
        daily = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": "20240102",
             "open": 9.5, "high": 10.0, "low": 9.0, "close": 9.8,
             "pre_close": 9.5, "change": 0.3, "pct_chg": 3.16, "vol": 10000, "amount": 100000},
            {"ts_code": "000001.SZ", "trade_date": "20240103",
             "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2,
             "pre_close": 9.8, "change": 0.4, "pct_chg": 4.08, "vol": 12000, "amount": 120000},
            {"ts_code": "000001.SZ", "trade_date": "20240104",
             "open": 10.2, "high": 10.6, "low": 10.0, "close": 10.4,
             "pre_close": 10.2, "change": 0.2, "pct_chg": 1.96, "vol": 11000, "amount": 110000},
            {"ts_code": "000001.SZ", "trade_date": "20240105",
             "open": 10.4, "high": 10.8, "low": 10.2, "close": 10.6,
             "pre_close": 10.4, "change": 0.2, "pct_chg": 1.92, "vol": 13000, "amount": 130000},
            {"ts_code": "000001.SZ", "trade_date": "20240108",
             "open": 10.6, "high": 11.0, "low": 10.4, "close": 10.8,
             "pre_close": 10.6, "change": 0.2, "pct_chg": 1.89, "vol": 14000, "amount": 140000},
            # Exit: close is NaN
            {"ts_code": "000001.SZ", "trade_date": "20240109",
             "open": 10.8, "high": 12.5, "low": 10.6, "close": np.nan,
             "pre_close": 10.8, "change": 1.2, "pct_chg": 11.11, "vol": 20000, "amount": 200000},
        ])
        adj = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": d, "adj_factor": 1.0}
            for d in ["20240102", "20240103", "20240104", "20240105", "20240108", "20240109"]
        ])
        return daily, adj

    def test_missing_exit_close_gives_nan(self, toy_calendar, data_with_missing_close):
        daily, adj = data_with_missing_close
        result = compute_forward_returns(daily, adj, toy_calendar)
        row = result[result["trade_date"] == "20240102"]
        assert len(row) == 1
        assert pd.isna(row.iloc[0]["forward_return_1o_5c"]), (
            "forward_return should be NaN when exit close is missing"
        )


# ── Weekend / natural day tests ────────────────────────────────────────


class TestWeekendNotMisused:
    """Verify that weekends / natural days are NEVER used in date offsets."""

    def test_t_plus_1_from_friday_skips_weekend(self, toy_calendar):
        """T=20240105 (Fri) → T+1 must be 20240108 (Mon), not 20240106 (Sat)."""
        result = toy_calendar.offset_trading_day("20240105", 1)
        assert result == "20240108", f"T+1 from Friday should be Monday, got {result}"

    def test_t_plus_5_crosses_weekend(self, toy_calendar):
        """T=20240102 → T+5 = 20240109, weekend days 06/07 skipped."""
        result = toy_calendar.offset_trading_day("20240102", 5)
        assert result == "20240109"

    def test_no_saturday_in_trading_days(self, toy_calendar):
        assert not toy_calendar.is_trading_day("20240106")

    def test_no_sunday_in_trading_days(self, toy_calendar):
        assert not toy_calendar.is_trading_day("20240107")

    def test_forward_return_dates_skip_weekends(self, toy_calendar):
        """In the toy example, entry and exit dates should skip weekends."""
        daily = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": d,
             "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
             "pre_close": 10.0, "change": 0.5, "pct_chg": 5.0, "vol": 10000, "amount": 100000}
            for d in ["20240102", "20240103", "20240104", "20240105", "20240108", "20240109", "20240110"]
        ])
        adj = pd.DataFrame([
            {"ts_code": "000001.SZ", "trade_date": d, "adj_factor": 1.0}
            for d in ["20240102", "20240103", "20240104", "20240105", "20240108", "20240109", "20240110"]
        ])
        result = compute_forward_returns(daily, adj, toy_calendar)

        row_t2 = result[result["trade_date"] == "20240102"]
        if len(row_t2) > 0:
            r = row_t2.iloc[0]
            # entry=20240103, exit=20240109 — no weekend dates
            assert r["entry_date"] == "20240103"
            assert r["exit_date"] == "20240109"
            assert r["entry_date"] != "20240106"  # not Saturday
            assert r["exit_date"] != "20240107"   # not Sunday


# ── Ranking label tests ────────────────────────────────────────────────


class TestRankingLabels:
    @pytest.fixture
    def multi_stock_returns(self):
        """5 stocks on one trade_date with known forward returns."""
        return pd.DataFrame({
            "ts_code": ["A", "B", "C", "D", "E"],
            "trade_date": ["20240102"] * 5,
            "forward_return_1o_5c": [-0.05, -0.01, 0.02, 0.05, 0.10],
        })

    def test_label_quantile_direction(self, multi_stock_returns):
        """Higher forward return → higher label_quantile."""
        ranked = build_ranking_labels(multi_stock_returns, num_quantiles=5, min_samples_per_day=3)
        assert len(ranked) == 5

        # Stock E (highest return 0.10) should have highest quantile
        e_row = ranked[ranked["ts_code"] == "E"].iloc[0]
        a_row = ranked[ranked["ts_code"] == "A"].iloc[0]
        assert e_row["label_quantile"] > a_row["label_quantile"], (
            f"E (ret=0.10) quantile={e_row['label_quantile']} should be > "
            f"A (ret=-0.05) quantile={a_row['label_quantile']}"
        )

    def test_label_quantile_non_negative_integer(self, multi_stock_returns):
        ranked = build_ranking_labels(multi_stock_returns, num_quantiles=5, min_samples_per_day=3)
        assert (ranked["label_quantile"] >= 0).all()
        assert ranked["label_quantile"].dtype in (np.int64, np.int32, int)

    def test_label_quantile_range(self, multi_stock_returns):
        ranked = build_ranking_labels(multi_stock_returns, num_quantiles=5, min_samples_per_day=3)
        assert ranked["label_quantile"].max() <= 4  # 0..4 for 5 quantiles

    def test_label_rank_pct_range(self, multi_stock_returns):
        ranked = build_ranking_labels(multi_stock_returns, num_quantiles=5, min_samples_per_day=3)
        assert (ranked["label_rank_pct"] >= 0).all()
        assert (ranked["label_rank_pct"] <= 1).all()

    def test_group_id_is_trade_date(self, multi_stock_returns):
        ranked = build_ranking_labels(multi_stock_returns, num_quantiles=5, min_samples_per_day=3)
        assert (ranked["group_id"] == "20240102").all()

    def test_group_size_correct(self, multi_stock_returns):
        ranked = build_ranking_labels(multi_stock_returns, num_quantiles=5, min_samples_per_day=3)
        assert (ranked["group_size"] == 5).all()

    def test_skip_day_with_too_few_samples(self):
        """Days with fewer than min_samples_per_day should be skipped."""
        df = pd.DataFrame({
            "ts_code": ["A", "B"],
            "trade_date": ["20240102"] * 2,
            "forward_return_1o_5c": [0.01, 0.02],
        })
        ranked = build_ranking_labels(df, num_quantiles=5, min_samples_per_day=5)
        assert len(ranked) == 0, "Should skip day with only 2 samples when min=5"

    def test_nan_forward_returns_excluded(self):
        """Rows with NaN forward_return should be excluded from ranking."""
        df = pd.DataFrame({
            "ts_code": ["A", "B", "C", "D", "E"],
            "trade_date": ["20240102"] * 5,
            "forward_return_1o_5c": [0.01, np.nan, 0.03, 0.04, 0.05],
        })
        ranked = build_ranking_labels(df, num_quantiles=4, min_samples_per_day=3)
        assert "B" not in ranked["ts_code"].values
        assert len(ranked) == 4
