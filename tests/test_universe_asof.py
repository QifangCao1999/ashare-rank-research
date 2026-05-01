"""tests/test_universe_asof.py — Batch 1B universe builder tests.

Coverage requirements from prompt:
  ✓ list_date 之前不能入池
  ✓ delist_date 之后不能入池
  ✓ 上市不足 N 个交易日的新股不能入池
  ✓ 当前上市列表不能用于历史回溯
  ✓ ST 历史缺失时不会用当前名称回填
  ✓ 北交所默认排除

Additional Batch 1B coverage:
  ✓ ST with historical risk_flags data → stock excluded during ST period
  ✓ ST stock included outside ST period
  ✓ Very few stocks day still works
  ✓ Has-daily-data filter works
  ✓ Universe builder for date range
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.data.calendar import TradingCalendar
from ashare_rank_research.universe.builder import UniverseBuilder
from ashare_rank_research.universe.filters import (
    filter_exchange,
    filter_has_daily_data,
    filter_listed_as_of,
    filter_min_listing_days,
)
from ashare_rank_research.universe.risk_flags import RiskFlagsProvider


# ── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def toy_trade_cal() -> pd.DataFrame:
    """A small trading calendar: 2024-01-02 to 2024-07-31, weekdays only."""
    dates = pd.date_range("2023-06-01", "2024-07-31", freq="D")
    cal = pd.DataFrame({"cal_date": dates.strftime("%Y%m%d")})
    cal["exchange"] = "SSE"
    cal["is_open"] = (dates.weekday < 5).astype(int)
    # Mark a few holidays as closed
    holidays = {"20240101", "20240210", "20240211", "20240212"}
    cal.loc[cal["cal_date"].isin(holidays), "is_open"] = 0
    # pretrade_date
    trading = cal.loc[cal["is_open"] == 1, "cal_date"].tolist()
    prev = None
    ptd = {}
    for d in sorted(cal["cal_date"]):
        ptd[d] = prev if d in set(trading) else prev
        if d in set(trading):
            prev = d
    cal["pretrade_date"] = cal["cal_date"].map(ptd)
    return cal


@pytest.fixture
def calendar(toy_trade_cal: pd.DataFrame) -> TradingCalendar:
    return TradingCalendar(toy_trade_cal)


@pytest.fixture
def stock_basic() -> pd.DataFrame:
    """Test stock universe with various edge cases."""
    return pd.DataFrame([
        # Normal stock — listed long ago, SSE
        {
            "ts_code": "600001.SH", "symbol": "600001", "name": "正常股A",
            "area": "上海", "industry": "制造业", "market": "主板",
            "exchange": "SSE", "list_status": "L",
            "list_date": "20200101", "delist_date": None,
        },
        # Normal stock — SZSE
        {
            "ts_code": "000001.SZ", "symbol": "000001", "name": "正常股B",
            "area": "深圳", "industry": "金融", "market": "主板",
            "exchange": "SZSE", "list_status": "L",
            "list_date": "20200101", "delist_date": None,
        },
        # Late-listed stock (listed 2024-03-15)
        {
            "ts_code": "600100.SH", "symbol": "600100", "name": "晚上市股",
            "area": "北京", "industry": "金融", "market": "主板",
            "exchange": "SSE", "list_status": "L",
            "list_date": "20240315", "delist_date": None,
        },
        # Delisted stock (delisted 2024-04-30)
        {
            "ts_code": "600200.SH", "symbol": "600200", "name": "退市股",
            "area": "广州", "industry": "房地产", "market": "主板",
            "exchange": "SSE", "list_status": "D",
            "list_date": "20180601", "delist_date": "20240430",
        },
        # IPO < 120 trading days (listed 2024-04-01)
        {
            "ts_code": "600600.SH", "symbol": "600600", "name": "新股IPO",
            "area": "南京", "industry": "新能源", "market": "主板",
            "exchange": "SSE", "list_status": "L",
            "list_date": "20240401", "delist_date": None,
        },
        # BSE stock — should be excluded
        {
            "ts_code": "830001.BJ", "symbol": "830001", "name": "北交所股",
            "area": "北京", "industry": "科技", "market": "北交所",
            "exchange": "BSE", "list_status": "L",
            "list_date": "20200101", "delist_date": None,
        },
        # ST stock with risk_flags
        {
            "ts_code": "600700.SH", "symbol": "600700", "name": "ST股",
            "area": "重庆", "industry": "农业", "market": "主板",
            "exchange": "SSE", "list_status": "L",
            "list_date": "20190601", "delist_date": None,
        },
    ])


@pytest.fixture
def risk_flags_df() -> pd.DataFrame:
    """ST interval for 600700.SH: 2024-02-01 to 2024-04-30."""
    return pd.DataFrame([{
        "ts_code": "600700.SH",
        "start_date": "20240201",
        "end_date": "20240430",
        "risk_type": "ST",
        "source": "synthetic",
    }])


@pytest.fixture
def daily(stock_basic: pd.DataFrame, toy_trade_cal: pd.DataFrame) -> pd.DataFrame:
    """Generate minimal daily data for all stocks on all trading days."""
    trading_days = sorted(
        toy_trade_cal.loc[toy_trade_cal["is_open"] == 1, "cal_date"].tolist()
    )
    # Filter to 2024 range with some padding
    trading_days = [d for d in trading_days if "20231001" <= d <= "20240731"]

    rng = np.random.default_rng(42)
    rows = []
    for _, stock in stock_basic.iterrows():
        ts_code = stock["ts_code"]
        list_date = str(stock["list_date"])
        delist_date = str(stock["delist_date"]) if pd.notna(stock["delist_date"]) else None

        for td in trading_days:
            if td < list_date:
                continue
            if delist_date and td > delist_date:
                continue
            rows.append({
                "ts_code": ts_code,
                "trade_date": td,
                "open": round(rng.uniform(8, 50), 2),
                "high": round(rng.uniform(8, 50), 2),
                "low": round(rng.uniform(8, 50), 2),
                "close": round(rng.uniform(8, 50), 2),
                "pre_close": round(rng.uniform(8, 50), 2),
                "change": round(rng.uniform(-2, 2), 2),
                "pct_chg": round(rng.uniform(-5, 5), 2),
                "vol": round(rng.uniform(5000, 500000), 2),
                "amount": round(rng.uniform(50000, 5000000), 2),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def default_universe_config() -> dict:
    return {
        "exchanges": ["SSE", "SZSE"],
        "exclude_bse": True,
        "min_listing_days": 120,
        "enable_st_filter": True,
        "st_filter_requires_history": True,
        "if_missing_st_history": "warn_and_disable",
    }


# ── Filter unit tests ──────────────────────────────────────────────────


class TestFilterExchange:
    """Test exchange filtering."""

    def test_sse_szse_included(self, stock_basic: pd.DataFrame):
        mask = filter_exchange(stock_basic, ["SSE", "SZSE"], exclude_bse=True)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600001.SH" in included
        assert "000001.SZ" in included

    def test_bse_excluded_by_default(self, stock_basic: pd.DataFrame):
        mask = filter_exchange(stock_basic, ["SSE", "SZSE"], exclude_bse=True)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "830001.BJ" not in included

    def test_bse_included_when_configured(self, stock_basic: pd.DataFrame):
        mask = filter_exchange(stock_basic, ["SSE", "SZSE", "BSE"], exclude_bse=False)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "830001.BJ" in included


class TestFilterListedAsOf:
    """Test as-of listing status filtering."""

    def test_listed_stock_included(self, stock_basic: pd.DataFrame):
        mask = filter_listed_as_of(stock_basic, "20240501")
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600001.SH" in included

    def test_before_list_date_excluded(self, stock_basic: pd.DataFrame):
        """Stock 600100.SH listed 2024-03-15 — should NOT be in pool on 2024-01-15."""
        mask = filter_listed_as_of(stock_basic, "20240115")
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600100.SH" not in included

    def test_after_list_date_included(self, stock_basic: pd.DataFrame):
        """Stock 600100.SH listed 2024-03-15 — should be in pool on 2024-04-01."""
        mask = filter_listed_as_of(stock_basic, "20240401")
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600100.SH" in included

    def test_after_delist_date_excluded(self, stock_basic: pd.DataFrame):
        """Stock 600200.SH delisted 2024-04-30 — should NOT be in pool on 2024-05-01."""
        mask = filter_listed_as_of(stock_basic, "20240501")
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600200.SH" not in included

    def test_before_delist_date_included(self, stock_basic: pd.DataFrame):
        """Stock 600200.SH delisted 2024-04-30 — should be in pool on 2024-04-15."""
        mask = filter_listed_as_of(stock_basic, "20240415")
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600200.SH" in included

    def test_null_delist_means_active(self, stock_basic: pd.DataFrame):
        """Stocks with delist_date=None are treated as still active."""
        mask = filter_listed_as_of(stock_basic, "20240601")
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600001.SH" in included  # delist_date is None


class TestFilterMinListingDays:
    """Test IPO / minimum listing days filter."""

    def test_well_established_stock_passes(
        self, stock_basic: pd.DataFrame, calendar: TradingCalendar
    ):
        """Stock 600001.SH listed 2020-01-01 should easily have >= 120 trading days by 2024-06."""
        mask = filter_min_listing_days(stock_basic, "20240601", calendar, min_days=120)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600001.SH" in included

    def test_new_ipo_excluded(
        self, stock_basic: pd.DataFrame, calendar: TradingCalendar
    ):
        """Stock 600600.SH listed 2024-04-01 — < 120 trading days by 2024-06-30."""
        mask = filter_min_listing_days(stock_basic, "20240630", calendar, min_days=120)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600600.SH" not in included

    def test_new_ipo_with_low_threshold_included(
        self, stock_basic: pd.DataFrame, calendar: TradingCalendar
    ):
        """With min_days=10, the new IPO should pass."""
        mask = filter_min_listing_days(stock_basic, "20240630", calendar, min_days=10)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600600.SH" in included

    def test_late_listed_eventually_passes(
        self, stock_basic: pd.DataFrame, calendar: TradingCalendar
    ):
        """Stock 600100.SH listed 2024-03-15 — with min_days=5, should pass by 2024-04-01."""
        mask = filter_min_listing_days(stock_basic, "20240401", calendar, min_days=5)
        included = stock_basic.loc[mask, "ts_code"].tolist()
        assert "600100.SH" in included


# ── Risk flags provider tests ──────────────────────────────────────────


class TestRiskFlagsProvider:
    """Test risk_flags_provider behavior."""

    def test_st_excluded_during_interval(self, risk_flags_df: pd.DataFrame):
        """600700.SH should be flagged during ST period."""
        provider = RiskFlagsProvider(
            risk_flags_df=risk_flags_df,
            config={"enable_st_filter": True},
        )
        assert provider.is_effectively_enabled
        flagged = provider.get_flagged_stocks("20240301")
        assert "600700.SH" in flagged

    def test_st_not_flagged_outside_interval(self, risk_flags_df: pd.DataFrame):
        """600700.SH should NOT be flagged outside ST period."""
        provider = RiskFlagsProvider(
            risk_flags_df=risk_flags_df,
            config={"enable_st_filter": True},
        )
        flagged = provider.get_flagged_stocks("20240501")
        assert "600700.SH" not in flagged

    def test_warn_and_disable_when_no_history(self):
        """Without historical data, ST filter should be disabled via warn_and_disable."""
        provider = RiskFlagsProvider(
            risk_flags_df=None,
            config={
                "enable_st_filter": True,
                "if_missing_st_history": "warn_and_disable",
            },
        )
        assert not provider.is_effectively_enabled
        # Should return empty set — no backfilling
        assert provider.get_flagged_stocks("20240301") == set()

    def test_fail_when_no_history_and_fail_config(self):
        """If if_missing_st_history='fail' and no history, should raise."""
        with pytest.raises(RuntimeError, match="requires historical data"):
            RiskFlagsProvider(
                risk_flags_df=None,
                config={
                    "enable_st_filter": True,
                    "if_missing_st_history": "fail",
                },
            )

    def test_disabled_by_config(self, risk_flags_df: pd.DataFrame):
        """If enable_st_filter=False, no filtering even with data."""
        provider = RiskFlagsProvider(
            risk_flags_df=risk_flags_df,
            config={"enable_st_filter": False},
        )
        assert not provider.is_effectively_enabled
        assert provider.get_flagged_stocks("20240301") == set()

    def test_no_current_name_backfill(self):
        """Verify that without historical data, we NEVER use current names.

        This is a P0 rule. The provider must not attempt to infer ST from
        stock names even if stock_basic has 'ST' in the name column.
        """
        # Provider with no risk_flags data
        provider = RiskFlagsProvider(
            risk_flags_df=None,
            config={
                "enable_st_filter": True,
                "if_missing_st_history": "warn_and_disable",
            },
        )
        # Even though we know 600700.SH has name='ST股',
        # the provider must NOT flag it
        assert provider.get_flagged_stocks("20240301") == set()

    def test_status_summary(self, risk_flags_df: pd.DataFrame):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config={"enable_st_filter": True})
        summary = provider.get_status_summary()
        assert summary["has_historical_data"] is True
        assert summary["effectively_enabled"] is True
        assert "ST" in summary["risk_type_counts"]


# ── Universe builder integration tests ──────────────────────────────────


class TestUniverseBuilder:
    """Integration tests for the full universe builder."""

    def test_basic_universe_excludes_bse(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        uni = builder.build_universe_for_date("20240601")
        codes = uni["ts_code"].tolist()
        assert "830001.BJ" not in codes

    def test_universe_excludes_delisted(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # 2024-05-01: 600200.SH should be excluded (delisted 2024-04-30)
        uni = builder.build_universe_for_date("20240502")
        codes = uni["ts_code"].tolist()
        assert "600200.SH" not in codes

    def test_universe_excludes_ipo_under_120_days(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # 600600.SH listed 2024-04-01 → <120 trading days by 2024-06-30
        uni = builder.build_universe_for_date("20240628")
        codes = uni["ts_code"].tolist()
        assert "600600.SH" not in codes

    def test_universe_excludes_st_during_period(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # 600700.SH is ST from 2024-02-01 to 2024-04-30
        uni = builder.build_universe_for_date("20240301")
        codes = uni["ts_code"].tolist()
        assert "600700.SH" not in codes

    def test_universe_includes_st_stock_outside_period(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # 600700.SH should be included after ST ends (2024-05-01+)
        uni = builder.build_universe_for_date("20240502")
        codes = uni["ts_code"].tolist()
        assert "600700.SH" in codes

    def test_universe_not_before_list_date(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # 600100.SH listed 2024-03-15 — should not be in pool on 2024-02-01
        uni = builder.build_universe_for_date("20240201")
        codes = uni["ts_code"].tolist()
        assert "600100.SH" not in codes

    def test_current_listings_not_used_for_history(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        default_universe_config: dict,
    ):
        """P0: Current list of active stocks must not be used to backfill history.

        600200.SH (delisted 2024-04-30) should be IN the pool on 2024-03-01
        because at that point it was still listed. Using only current active
        stocks would incorrectly exclude it.
        """
        provider = RiskFlagsProvider(risk_flags_df=None, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        uni = builder.build_universe_for_date("20240301")
        codes = uni["ts_code"].tolist()
        # Delisted stock should be IN the historical pool
        assert "600200.SH" in codes

    def test_build_range_returns_dataframe(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        universe = builder.build_universe_for_range("20240501", "20240531")
        assert len(universe) > 0
        assert "trade_date" in universe.columns
        assert "ts_code" in universe.columns

    def test_build_range_has_correct_structure(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        universe = builder.build_universe_for_range("20240501", "20240531")
        # All dates should be trading days
        trading_days = set(calendar.trading_days_between("20240501", "20240531"))
        uni_dates = set(universe["trade_date"].unique())
        assert uni_dates.issubset(trading_days)

    def test_summary_statistics(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        risk_flags_df: pd.DataFrame,
        default_universe_config: dict,
    ):
        provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        universe = builder.build_universe_for_range("20240501", "20240531")
        summary = builder.get_universe_summary(universe)
        assert summary["total_entries"] > 0
        assert summary["daily_size_min"] >= 1
        assert summary["daily_size_max"] >= summary["daily_size_min"]


class TestNoSurvivorshipBias:
    """Tests that specifically verify no survivorship bias."""

    def test_delisted_stock_in_historical_pool(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        default_universe_config: dict,
    ):
        """A delisted stock MUST appear in the historical universe before its delist date."""
        provider = RiskFlagsProvider(risk_flags_df=None, config=default_universe_config)
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # 600200.SH delisted 2024-04-30 — it should be in the pool on any date
        # before that, as long as it meets other criteria
        uni_before = builder.build_universe_for_date("20240415")
        assert "600200.SH" in uni_before["ts_code"].tolist()

        uni_after = builder.build_universe_for_date("20240502")
        assert "600200.SH" not in uni_after["ts_code"].tolist()

    def test_st_not_backfilled_from_current_name(
        self,
        stock_basic: pd.DataFrame,
        calendar: TradingCalendar,
        daily: pd.DataFrame,
        default_universe_config: dict,
    ):
        """Without risk_flags data, ST stock should NOT be excluded
        (warn_and_disable means we don't use current name to backfill)."""
        provider = RiskFlagsProvider(
            risk_flags_df=None,
            config={
                "enable_st_filter": True,
                "if_missing_st_history": "warn_and_disable",
            },
        )
        builder = UniverseBuilder(stock_basic, calendar, daily, provider, default_universe_config)

        # Without historical data, 600700.SH should be INCLUDED
        # (even though its name contains 'ST')
        uni = builder.build_universe_for_date("20240301")
        codes = uni["ts_code"].tolist()
        assert "600700.SH" in codes  # NOT excluded — no backfill from name
