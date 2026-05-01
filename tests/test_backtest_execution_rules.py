"""Tests for Batch 4 — backtest execution rules.

Covers:
  1. T-day signal does NOT use T+1 information.
  2. T+1 open missing → buy fails.
  3. T+5 close missing → sell delayed.
  4. Limit-up → cannot buy (when enforce_price_limit=true).
  5. Limit-down → cannot sell (when enforce_price_limit=true).
  6. 5 overlapping holding batches logic correct.
  7. Cost deduction direction correct.
  8. Basic end-to-end backtest produces valid results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.backtest.costs import TransactionCosts
from ashare_rank_research.backtest.execution import (
    ExecutionConfig,
    check_buy_feasibility,
    is_limit_down,
    is_limit_up,
    resolve_sell,
)
from ashare_rank_research.backtest.portfolio import (
    Batch,
    Position,
    build_equity_curve,
    build_position_log,
    compute_summary,
)
from ashare_rank_research.backtest.simulator import run_backtest
from ashare_rank_research.data.calendar import TradingCalendar


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def toy_calendar() -> TradingCalendar:
    """A toy calendar: 2024-01-02 to 2024-01-31, weekdays only."""
    dates = pd.date_range("2024-01-01", "2024-02-28", freq="D")
    cal = pd.DataFrame({"cal_date": dates.strftime("%Y%m%d")})
    cal["is_open"] = (dates.weekday < 5).astype(int)
    # Mark Jan 1 as holiday
    cal.loc[cal["cal_date"] == "20240101", "is_open"] = 0
    return TradingCalendar(cal)


@pytest.fixture
def toy_daily() -> pd.DataFrame:
    """Toy daily data for 3 stocks over Jan 2024."""
    dates = pd.bdate_range("2024-01-02", "2024-02-28")
    td_strs = [d.strftime("%Y%m%d") for d in dates]
    rows = []
    rng = np.random.default_rng(42)

    for ts_code in ["A.SH", "B.SH", "C.SH"]:
        price = 10.0
        for td in td_strs:
            pre = price
            ret = rng.normal(0, 0.02)
            close = round(pre * (1 + ret), 2)
            open_ = round(pre * (1 + rng.normal(0, 0.005)), 2)
            high = round(max(open_, close) * 1.005, 2)
            low = round(min(open_, close) * 0.995, 2)
            rows.append({
                "ts_code": ts_code,
                "trade_date": td,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "pre_close": round(pre, 2),
                "pct_chg": round((close - pre) / pre * 100, 2),
                "change": round(close - pre, 2),
                "vol": 100000,
                "amount": 1000000,
                "adj_factor": 1.0,
            })
            price = close

    return pd.DataFrame(rows)


@pytest.fixture
def toy_predictions() -> pd.DataFrame:
    """Predictions for 3 stocks on 2 signal dates."""
    return pd.DataFrame([
        {"trade_date": "20240102", "ts_code": "A.SH", "score": 3.0},
        {"trade_date": "20240102", "ts_code": "B.SH", "score": 2.0},
        {"trade_date": "20240102", "ts_code": "C.SH", "score": 1.0},
        {"trade_date": "20240109", "ts_code": "A.SH", "score": 1.0},
        {"trade_date": "20240109", "ts_code": "B.SH", "score": 3.0},
        {"trade_date": "20240109", "ts_code": "C.SH", "score": 2.0},
    ])


@pytest.fixture
def toy_adj_factor(toy_daily: pd.DataFrame) -> pd.DataFrame:
    """Adj factor = 1.0 for all."""
    return toy_daily[["ts_code", "trade_date"]].assign(adj_factor=1.0)


@pytest.fixture
def base_cfg() -> dict:
    return {
        "backtest": {
            "top_k": 2,
            "holding_period": 5,
            "enforce_price_limit": False,
            "skip_untradable_buy": True,
            "use_next_candidate": False,
            "max_sell_delay_days": 3,
        },
        "transaction_costs": {
            "commission_rate": 0.0003,
            "stamp_tax_rate": 0.001,
            "slippage_bps": 5,
        },
    }


# ═════════════════════════════════════════════════════════════════════════
# 1. Signal does not use T+1 info
# ═════════════════════════════════════════════════════════════════════════


class TestSignalTiming:
    """Verify that signal date T only uses data ≤ T."""

    def test_predictions_date_is_signal_date(self, toy_predictions):
        """trade_date in predictions is the signal date (T), NOT the entry date."""
        # The backtest should use T+1 as entry, T+5 as exit
        assert set(toy_predictions["trade_date"]) == {"20240102", "20240109"}

    def test_entry_date_is_after_signal(self, toy_calendar):
        """T+1 must be strictly after T in trading calendar."""
        signal = "20240102"
        entry = toy_calendar.offset_trading_day(signal, 1)
        assert entry == "20240103"
        assert entry > signal

    def test_exit_date_is_t_plus_5(self, toy_calendar):
        """Planned exit = T+5 in trading calendar."""
        signal = "20240102"
        exit_d = toy_calendar.offset_trading_day(signal, 5)
        assert exit_d == "20240109"


# ═════════════════════════════════════════════════════════════════════════
# 2. T+1 open missing → buy fails
# ═════════════════════════════════════════════════════════════════════════


class TestBuyFailureOpenMissing:

    def test_open_nan_buy_fails(self, toy_daily):
        """If entry open is NaN, buy must fail."""
        df = toy_daily.copy()
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240103")
        df.loc[mask, "open"] = np.nan

        exec_cfg = ExecutionConfig()
        result = check_buy_feasibility("A.SH", "20240103", df, exec_cfg)
        assert result["feasible"] is False
        assert result["reason"] == "open_missing"

    def test_no_data_buy_fails(self, toy_daily):
        """If stock has no row on entry date, buy must fail."""
        exec_cfg = ExecutionConfig()
        result = check_buy_feasibility("NONEXIST.SH", "20240103", toy_daily, exec_cfg)
        assert result["feasible"] is False
        assert result["reason"] == "no_data"

    def test_normal_buy_succeeds(self, toy_daily):
        """Normal case: open exists → buy succeeds."""
        exec_cfg = ExecutionConfig()
        result = check_buy_feasibility("A.SH", "20240103", toy_daily, exec_cfg)
        assert result["feasible"] is True
        assert result["entry_open"] > 0


# ═════════════════════════════════════════════════════════════════════════
# 3. T+5 close missing → sell delayed
# ═════════════════════════════════════════════════════════════════════════


class TestSellDelay:

    def test_close_nan_triggers_delay(self, toy_daily, toy_calendar):
        """If planned exit close is NaN, sell should delay to next day."""
        df = toy_daily.copy()
        # Remove close on planned exit date
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240109")
        df.loc[mask, "close"] = np.nan

        exec_cfg = ExecutionConfig(max_sell_delay_days=3)
        result = resolve_sell("A.SH", "20240109", df, toy_calendar, exec_cfg)

        assert result["resolved"] is True
        assert result["actual_exit_date"] == "20240110"
        assert result["delay_days"] == 1

    def test_max_delay_exceeded_unresolved(self, toy_daily, toy_calendar):
        """If close NaN for max_delay+1 days, position is unresolved."""
        df = toy_daily.copy()
        for d in ["20240109", "20240110", "20240111", "20240112"]:
            mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == d)
            df.loc[mask, "close"] = np.nan

        exec_cfg = ExecutionConfig(max_sell_delay_days=3)
        result = resolve_sell("A.SH", "20240109", df, toy_calendar, exec_cfg)

        assert result["resolved"] is False
        assert result["reason"] == "max_delay_exceeded"

    def test_normal_sell_no_delay(self, toy_daily, toy_calendar):
        """Normal case: close exists → no delay."""
        exec_cfg = ExecutionConfig()
        result = resolve_sell("A.SH", "20240109", toy_daily, toy_calendar, exec_cfg)
        assert result["resolved"] is True
        assert result["delay_days"] == 0


# ═════════════════════════════════════════════════════════════════════════
# 4. Limit-up → cannot buy (when enforce_price_limit=true)
# ═════════════════════════════════════════════════════════════════════════


class TestLimitUp:

    def _make_limit_up_row(self):
        return pd.Series({
            "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0,
            "pre_close": 10.0, "pct_chg": 10.0,
        })

    def test_is_limit_up_detects(self):
        row = self._make_limit_up_row()
        assert is_limit_up(row, threshold=0.098)

    def test_normal_bar_not_limit_up(self):
        row = pd.Series({
            "open": 10.5, "high": 11.0, "low": 10.3, "close": 10.8,
            "pre_close": 10.0, "pct_chg": 8.0,
        })
        assert is_limit_up(row) is False

    def test_limit_up_blocks_buy_when_enforced(self, toy_daily):
        """enforce_price_limit=true should block buy on limit-up day."""
        df = toy_daily.copy()
        # Inject limit-up on 20240103 for A.SH
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240103")
        pre = df.loc[mask, "pre_close"].iloc[0]
        lp = round(pre * 1.1, 2)
        df.loc[mask, "open"] = lp
        df.loc[mask, "high"] = lp
        df.loc[mask, "low"] = lp
        df.loc[mask, "close"] = lp
        df.loc[mask, "pct_chg"] = 10.0

        exec_cfg = ExecutionConfig(enforce_price_limit=True)
        result = check_buy_feasibility("A.SH", "20240103", df, exec_cfg)
        assert result["feasible"] is False
        assert result["reason"] == "limit_up"

    def test_limit_up_allowed_when_not_enforced(self, toy_daily):
        """enforce_price_limit=false should allow buy even on limit-up day."""
        df = toy_daily.copy()
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240103")
        pre = df.loc[mask, "pre_close"].iloc[0]
        lp = round(pre * 1.1, 2)
        df.loc[mask, "open"] = lp
        df.loc[mask, "high"] = lp
        df.loc[mask, "low"] = lp
        df.loc[mask, "close"] = lp
        df.loc[mask, "pct_chg"] = 10.0

        exec_cfg = ExecutionConfig(enforce_price_limit=False)
        result = check_buy_feasibility("A.SH", "20240103", df, exec_cfg)
        assert result["feasible"] is True


# ═════════════════════════════════════════════════════════════════════════
# 5. Limit-down → cannot sell (when enforce_price_limit=true)
# ═════════════════════════════════════════════════════════════════════════


class TestLimitDown:

    def _make_limit_down_row(self):
        return pd.Series({
            "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0,
            "pre_close": 10.0, "pct_chg": -10.0,
        })

    def test_is_limit_down_detects(self):
        row = self._make_limit_down_row()
        assert is_limit_down(row, threshold=0.098)

    def test_normal_bar_not_limit_down(self):
        row = pd.Series({
            "open": 9.5, "high": 10.0, "low": 9.3, "close": 9.8,
            "pre_close": 10.0, "pct_chg": -2.0,
        })
        assert is_limit_down(row) is False

    def test_limit_down_blocks_sell_and_delays(self, toy_daily, toy_calendar):
        """Limit-down on planned exit → sell delayed to next day."""
        df = toy_daily.copy()
        # Inject limit-down on 20240109 for A.SH
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240109")
        pre = df.loc[mask, "pre_close"].iloc[0]
        lp = round(pre * 0.9, 2)
        df.loc[mask, "open"] = lp
        df.loc[mask, "high"] = lp
        df.loc[mask, "low"] = lp
        df.loc[mask, "close"] = lp
        df.loc[mask, "pct_chg"] = -10.0

        exec_cfg = ExecutionConfig(enforce_price_limit=True, max_sell_delay_days=3)
        result = resolve_sell("A.SH", "20240109", df, toy_calendar, exec_cfg)

        # Should skip 20240109 (limit-down) and sell on 20240110
        assert result["resolved"] is True
        assert result["actual_exit_date"] == "20240110"
        assert result["delay_days"] == 1

    def test_limit_down_allowed_sell_when_not_enforced(self, toy_daily, toy_calendar):
        """enforce_price_limit=false → sell allowed even on limit-down."""
        df = toy_daily.copy()
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240109")
        pre = df.loc[mask, "pre_close"].iloc[0]
        lp = round(pre * 0.9, 2)
        df.loc[mask, "open"] = lp
        df.loc[mask, "high"] = lp
        df.loc[mask, "low"] = lp
        df.loc[mask, "close"] = lp
        df.loc[mask, "pct_chg"] = -10.0

        exec_cfg = ExecutionConfig(enforce_price_limit=False)
        result = resolve_sell("A.SH", "20240109", df, toy_calendar, exec_cfg)
        assert result["resolved"] is True
        assert result["delay_days"] == 0


# ═════════════════════════════════════════════════════════════════════════
# 6. Overlapping batches logic
# ═════════════════════════════════════════════════════════════════════════


class TestOverlappingBatches:

    def test_each_signal_date_creates_one_batch(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        """Each unique signal date should create exactly one batch."""
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        signal_dates = toy_predictions["trade_date"].unique()
        assert len(result.batches) == len(signal_dates)

    def test_batch_entry_exit_dates(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        """Each batch's entry=T+1, exit=T+5."""
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        for batch in result.batches:
            expected_entry = toy_calendar.offset_trading_day(batch.signal_date, 1)
            expected_exit = toy_calendar.offset_trading_day(batch.signal_date, 5)
            assert batch.entry_date == expected_entry
            assert batch.planned_exit_date == expected_exit

    def test_top_k_positions_per_batch(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        """Each batch attempts top_k positions."""
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        top_k = base_cfg["backtest"]["top_k"]
        for batch in result.batches:
            # Closed + skipped + unresolved = top_k (at most)
            closed = [p for p in batch.positions if p.status == "closed"]
            assert len(closed) <= top_k

    def test_overlapping_batches_different_signal_dates(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        """Multiple batches can coexist with overlapping holding periods."""
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        batch_dates = [b.signal_date for b in result.batches]
        assert len(batch_dates) == len(set(batch_dates)), "Each signal date should have exactly one batch"


# ═════════════════════════════════════════════════════════════════════════
# 7. Cost deduction direction
# ═════════════════════════════════════════════════════════════════════════


class TestCostDeduction:

    def test_buy_cost_positive(self):
        """Buy cost multiplier should be positive (increases effective price)."""
        costs = TransactionCosts()
        assert costs.buy_cost_multiplier() > 0

    def test_sell_cost_positive(self):
        """Sell cost multiplier should be positive (decreases effective price)."""
        costs = TransactionCosts()
        assert costs.sell_cost_multiplier() > 0

    def test_sell_cost_includes_stamp_tax(self):
        """Sell cost should include stamp tax (greater than buy cost)."""
        costs = TransactionCosts()
        assert costs.sell_cost_multiplier() > costs.buy_cost_multiplier()

    def test_net_return_less_than_gross(self):
        """Net return should be less than gross (costs reduce returns)."""
        costs = TransactionCosts(commission_rate=0.001, stamp_tax_rate=0.001, slippage_bps=10)
        gross = 0.05  # 5% gross
        net = costs.net_return(gross)
        assert net < gross

    def test_zero_gross_return_has_negative_net(self):
        """Zero gross return → negative net return (costs are deducted)."""
        costs = TransactionCosts()
        net = costs.net_return(0.0)
        assert net < 0

    def test_net_return_correct_formula(self):
        """Verify net return formula: (1+g) * (1-sell) / (1+buy) - 1."""
        costs = TransactionCosts(commission_rate=0.001, stamp_tax_rate=0.001, slippage_bps=0)
        gross = 0.10
        expected = (1 + gross) * (1 - costs.sell_cost_multiplier()) / (1 + costs.buy_cost_multiplier()) - 1
        assert abs(costs.net_return(gross) - expected) < 1e-12


# ═════════════════════════════════════════════════════════════════════════
# 8. End-to-end backtest
# ═════════════════════════════════════════════════════════════════════════


class TestEndToEnd:

    def test_backtest_produces_equity_curve(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        assert not result.equity_curve.empty
        assert "cumulative_return" in result.equity_curve.columns
        assert "batch_net_return" in result.equity_curve.columns

    def test_backtest_summary_keys(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        required_keys = {
            "total_batches", "total_positions_attempted", "total_skipped_buys",
            "total_delayed_sells", "total_unresolved", "cumulative_return",
            "annual_return", "volatility", "max_drawdown", "win_rate",
            "average_holding_return", "turnover_batches",
        }
        assert required_keys.issubset(set(result.summary.keys()))

    def test_backtest_position_log(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        assert not result.position_log.empty
        required_cols = {"signal_date", "ts_code", "entry_date", "status", "gross_return", "net_return"}
        assert required_cols.issubset(set(result.position_log.columns))

    def test_closed_positions_have_returns(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        closed = result.position_log.loc[result.position_log["status"] == "closed"]
        assert not closed.empty
        assert closed["gross_return"].notna().all()
        assert closed["net_return"].notna().all()

    def test_cumulative_return_starts_at_one_plus_weighted(
        self, toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg
    ):
        result = run_backtest(toy_predictions, toy_daily, toy_adj_factor, toy_calendar, base_cfg)
        ec = result.equity_curve
        first_cr = ec["cumulative_return"].iloc[0]
        # First cumulative return = 1 + weighted_batch_return
        first_weighted = ec["weighted_batch_return"].iloc[0]
        assert abs(first_cr - (1 + first_weighted)) < 1e-10


# ═════════════════════════════════════════════════════════════════════════
# 9. Use-next-candidate mode
# ═════════════════════════════════════════════════════════════════════════


class TestUseNextCandidate:

    def test_next_candidate_fills_slot(self, toy_daily, toy_calendar):
        """When use_next_candidate=true, skipped stock's slot is filled by next."""
        df = toy_daily.copy()
        # Make A.SH unavailable on 20240103 (open=NaN)
        mask = (df["ts_code"] == "A.SH") & (df["trade_date"] == "20240103")
        df.loc[mask, "open"] = np.nan

        preds = pd.DataFrame([
            {"trade_date": "20240102", "ts_code": "A.SH", "score": 3.0},
            {"trade_date": "20240102", "ts_code": "B.SH", "score": 2.0},
            {"trade_date": "20240102", "ts_code": "C.SH", "score": 1.0},
        ])

        adj = df[["ts_code", "trade_date"]].assign(adj_factor=1.0)

        cfg = {
            "backtest": {
                "top_k": 2,
                "holding_period": 5,
                "enforce_price_limit": False,
                "skip_untradable_buy": True,
                "use_next_candidate": True,
                "max_sell_delay_days": 3,
            },
            "transaction_costs": {
                "commission_rate": 0.0003,
                "stamp_tax_rate": 0.001,
                "slippage_bps": 5,
            },
        }

        result = run_backtest(preds, df, adj, toy_calendar, cfg)
        batch = result.batches[0]
        closed = [p for p in batch.positions if p.status == "closed"]
        # A.SH skipped, B.SH and C.SH should fill the 2 slots
        codes = {p.ts_code for p in closed}
        assert "B.SH" in codes
        assert "C.SH" in codes
        assert batch.skipped_buys == 1


# ═════════════════════════════════════════════════════════════════════════
# 10. Portfolio building helpers
# ═════════════════════════════════════════════════════════════════════════


class TestPortfolioHelpers:

    def test_build_equity_curve_empty(self):
        ec = build_equity_curve([])
        assert ec.empty

    def test_build_equity_curve_single_batch(self):
        batch = Batch(signal_date="20240102", entry_date="20240103", planned_exit_date="20240109")
        batch.positions.append(Position(
            ts_code="A.SH", signal_date="20240102", entry_date="20240103",
            planned_exit_date="20240109", entry_open=10.0, entry_adj=1.0,
            actual_exit_date="20240109", exit_close=10.5, exit_adj=1.0,
            gross_return=0.05, net_return=0.045, status="closed",
        ))
        # holding_period=1 → weight=1.0 → full return
        ec = build_equity_curve([batch], holding_period=1)
        assert len(ec) == 1
        assert abs(ec["cumulative_return"].iloc[0] - 1.045) < 1e-6

    def test_build_equity_curve_single_batch_weighted(self):
        batch = Batch(signal_date="20240102", entry_date="20240103", planned_exit_date="20240109")
        batch.positions.append(Position(
            ts_code="A.SH", signal_date="20240102", entry_date="20240103",
            planned_exit_date="20240109", entry_open=10.0, entry_adj=1.0,
            actual_exit_date="20240109", exit_close=10.5, exit_adj=1.0,
            gross_return=0.05, net_return=0.045, status="closed",
        ))
        # Default holding_period=5 → weight=0.2 → weighted return = 0.045 * 0.2 = 0.009
        ec = build_equity_curve([batch], holding_period=5)
        assert len(ec) == 1
        assert abs(ec["weighted_batch_return"].iloc[0] - 0.009) < 1e-6
        assert abs(ec["cumulative_return"].iloc[0] - 1.009) < 1e-6

    def test_position_log_columns(self):
        batch = Batch(signal_date="20240102", entry_date="20240103", planned_exit_date="20240109")
        batch.positions.append(Position(
            ts_code="A.SH", signal_date="20240102", entry_date="20240103",
            planned_exit_date="20240109", entry_open=10.0, entry_adj=1.0,
            status="closed", gross_return=0.05, net_return=0.04,
        ))
        log = build_position_log([batch])
        assert "signal_date" in log.columns
        assert "net_return" in log.columns
        assert "status" in log.columns
