"""Test mock data contract (Batch 1A).

Verifies that synthetic data:
  - Has complete schema for each table
  - Uses correct date formats (YYYYMMDD)
  - trade_cal only marks trading days as is_open=1
  - list_date / delist_date support as-of universe
  - adj_factor can be used for adjusted prices
  - Missing-value scenarios exist
  - Data can run through label pipeline
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.data.mock_generator import generate_mock_data


@pytest.fixture(scope="module")
def mock_data():
    """Generate mock data once for all tests in this module."""
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = generate_mock_data(
            output_dir=tmpdir,
            start_date="20240101",
            end_date="20240630",
            seed=42,
        )
        data = {name: pd.read_parquet(p) for name, p in paths.items()}
        yield data


# ── Schema completeness ────────────────────────────────────────────────


class TestStockBasicSchema:
    REQUIRED_COLS = {
        "ts_code", "symbol", "name", "area", "industry",
        "market", "exchange", "list_status", "list_date", "delist_date",
    }

    def test_columns_present(self, mock_data):
        sb = mock_data["stock_basic"]
        assert self.REQUIRED_COLS.issubset(sb.columns), (
            f"Missing columns: {self.REQUIRED_COLS - set(sb.columns)}"
        )

    def test_not_empty(self, mock_data):
        assert len(mock_data["stock_basic"]) > 0


class TestTradeCalSchema:
    REQUIRED_COLS = {"exchange", "cal_date", "is_open", "pretrade_date"}

    def test_columns_present(self, mock_data):
        tc = mock_data["trade_cal"]
        assert self.REQUIRED_COLS.issubset(tc.columns)

    def test_is_open_binary(self, mock_data):
        tc = mock_data["trade_cal"]
        assert set(tc["is_open"].unique()).issubset({0, 1})

    def test_weekends_not_trading(self, mock_data):
        """Weekends must NOT be marked as trading days."""
        tc = mock_data["trade_cal"]
        tc_dt = pd.to_datetime(tc["cal_date"], format="%Y%m%d")
        weekend_mask = tc_dt.dt.weekday >= 5
        weekend_open = tc.loc[weekend_mask, "is_open"]
        assert (weekend_open == 0).all(), "Some weekends are marked as trading days!"

    def test_date_format(self, mock_data):
        tc = mock_data["trade_cal"]
        # All dates should be 8-digit YYYYMMDD strings
        for d in tc["cal_date"].head(50):
            assert len(str(d)) == 8 and str(d).isdigit(), f"Bad date format: {d}"


class TestDailySchema:
    REQUIRED_COLS = {
        "ts_code", "trade_date", "open", "high", "low", "close",
        "pre_close", "change", "pct_chg", "vol", "amount",
    }

    def test_columns_present(self, mock_data):
        d = mock_data["daily"]
        assert self.REQUIRED_COLS.issubset(d.columns)

    def test_not_empty(self, mock_data):
        assert len(mock_data["daily"]) > 0

    def test_date_format(self, mock_data):
        d = mock_data["daily"]
        for dt in d["trade_date"].head(50):
            assert len(str(dt)) == 8 and str(dt).isdigit()


class TestAdjFactorSchema:
    REQUIRED_COLS = {"ts_code", "trade_date", "adj_factor"}

    def test_columns_present(self, mock_data):
        af = mock_data["adj_factor"]
        assert self.REQUIRED_COLS.issubset(af.columns)

    def test_positive_values(self, mock_data):
        af = mock_data["adj_factor"]
        assert (af["adj_factor"] > 0).all()


class TestDailyBasicSchema:
    REQUIRED_COLS = {
        "ts_code", "trade_date", "turnover_rate", "turnover_rate_f",
        "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm",
        "total_share", "float_share", "free_share", "total_mv", "circ_mv",
    }

    def test_columns_present(self, mock_data):
        db = mock_data["daily_basic"]
        assert self.REQUIRED_COLS.issubset(db.columns)


# ── Boundary scenarios ─────────────────────────────────────────────────


class TestBoundaryScenarios:
    def test_late_listed_stock_exists(self, mock_data):
        """At least one stock has list_date after 2024-01-01."""
        sb = mock_data["stock_basic"]
        late = sb[sb["list_date"] > "20240101"]
        assert len(late) > 0, "No late-listed stock found"

    def test_delisted_stock_exists(self, mock_data):
        """At least one stock has delist_date in sample period."""
        sb = mock_data["stock_basic"]
        delisted = sb[sb["delist_date"].notna()]
        assert len(delisted) > 0, "No delisted stock found"

    def test_adj_factor_change_exists(self, mock_data):
        """At least one stock has adj_factor != 1.0 on some dates."""
        af = mock_data["adj_factor"]
        changed = af[af["adj_factor"] != 1.0]
        assert len(changed) > 0, "No adj_factor change found"

    def test_missing_entry_open_exists(self, mock_data):
        """At least one row in daily has open=NaN."""
        d = mock_data["daily"]
        assert d["open"].isna().any(), "No missing entry open found"

    def test_missing_exit_close_exists(self, mock_data):
        """At least one row in daily has close=NaN."""
        d = mock_data["daily"]
        assert d["close"].isna().any(), "No missing exit close found"

    def test_daily_basic_missing_for_some_dates(self, mock_data):
        """At least one stock has daily rows without corresponding daily_basic."""
        daily = mock_data["daily"]
        db = mock_data["daily_basic"]
        merged = daily[["ts_code", "trade_date"]].merge(
            db[["ts_code", "trade_date"]],
            on=["ts_code", "trade_date"],
            how="left",
            indicator=True,
        )
        missing = merged[merged["_merge"] == "left_only"]
        assert len(missing) > 0, "No daily_basic missing case found"

    def test_list_date_delist_date_support_asof(self, mock_data):
        """list_date and delist_date fields can determine as-of status."""
        sb = mock_data["stock_basic"]
        # Check that list_date is always present
        assert sb["list_date"].notna().all()
        # Check format
        for d in sb["list_date"]:
            assert len(str(d)) == 8

    def test_weekend_skip_in_trade_cal(self, mock_data):
        """Verify at least one gap in trading days corresponds to a weekend."""
        tc = mock_data["trade_cal"]
        trading = tc.loc[tc["is_open"] == 1, "cal_date"].sort_values().tolist()
        found_gap = False
        for i in range(1, len(trading)):
            d1 = pd.Timestamp(trading[i - 1])
            d2 = pd.Timestamp(trading[i])
            gap = (d2 - d1).days
            if gap > 1:
                found_gap = True
                break
        assert found_gap, "No weekend gap found in trading days"


class TestCanRunLabelPipeline:
    """Smoke test: mock data can be fed through label computation."""

    def test_forward_return_computable(self, mock_data):
        from ashare_rank_research.data.calendar import TradingCalendar
        from ashare_rank_research.labels.forward_return import compute_forward_returns

        cal = TradingCalendar(mock_data["trade_cal"])
        fwd = compute_forward_returns(
            daily=mock_data["daily"],
            adj_factor=mock_data["adj_factor"],
            calendar=cal,
        )
        assert len(fwd) > 0
        assert "forward_return_1o_5c" in fwd.columns
        # At least some valid returns
        assert fwd["forward_return_1o_5c"].notna().any()
        # At least some missing returns (boundary cases)
        assert fwd["forward_return_1o_5c"].isna().any()
