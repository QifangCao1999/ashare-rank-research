"""Tests for P0 fix — backtest exposure normalization (no hidden leverage).

Verifies that:
  1. build_equity_curve weights each batch by 1/holding_period.
  2. Cumulative return uses weighted returns for compounding.
  3. With holding_period=5, each batch contributes 20% weight.
  4. The old hidden-leverage behaviour (100% per batch) is eliminated.
  5. compute_summary reports batch_weight.
  6. Backward compat: single-batch case still works correctly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ashare_rank_research.backtest.portfolio import (
    Batch,
    Position,
    build_equity_curve,
    build_position_log,
    compute_summary,
)


def _make_batch(signal_date: str, net_return: float) -> Batch:
    """Helper: create a batch with one closed position having the given net_return."""
    batch = Batch(
        signal_date=signal_date,
        entry_date=str(int(signal_date) + 1),  # dummy
        planned_exit_date=str(int(signal_date) + 5),
    )
    batch.positions.append(Position(
        ts_code="A.SH",
        signal_date=signal_date,
        entry_date=str(int(signal_date) + 1),
        planned_exit_date=str(int(signal_date) + 5),
        entry_open=10.0,
        entry_adj=1.0,
        actual_exit_date=str(int(signal_date) + 5),
        exit_close=10.0 * (1 + net_return),
        exit_adj=1.0,
        gross_return=net_return,
        net_return=net_return,
        status="closed",
    ))
    return batch


class TestWeightedEquityCurve:

    def test_weighted_column_exists(self):
        """Equity curve must contain weighted_batch_return column."""
        batch = _make_batch("20240102", 0.05)
        ec = build_equity_curve([batch], holding_period=5)
        assert "weighted_batch_return" in ec.columns

    def test_single_batch_weight(self):
        """Single batch: weighted_batch_return = net_return / 5."""
        batch = _make_batch("20240102", 0.10)
        ec = build_equity_curve([batch], holding_period=5)
        expected_weighted = 0.10 / 5
        assert abs(ec["weighted_batch_return"].iloc[0] - expected_weighted) < 1e-10

    def test_cumulative_uses_weighted(self):
        """Cumulative return should use weighted_batch_return, NOT raw batch_net_return."""
        batches = [
            _make_batch("20240102", 0.10),
            _make_batch("20240103", 0.05),
        ]
        ec = build_equity_curve(batches, holding_period=5)
        # cumulative = (1 + 0.10/5) * (1 + 0.05/5)
        expected = (1 + 0.02) * (1 + 0.01)
        assert abs(ec["cumulative_return"].iloc[-1] - expected) < 1e-10

    def test_five_batches_no_leverage(self):
        """Five overlapping batches at 10% raw return each should NOT produce
        a 5x leveraged result. With weight=1/5, effective return per batch = 2%.
        """
        batches = [_make_batch(f"2024010{i+1}", 0.10) for i in range(5)]
        ec = build_equity_curve(batches, holding_period=5)

        # Without fix (old code): cum = (1.10)^5 - 1 ≈ 61%
        # With fix: cum = (1.02)^5 - 1 ≈ 10.4%
        cum_ret = float(ec["cumulative_return"].iloc[-1]) - 1.0
        assert cum_ret < 0.15, f"Cumulative {cum_ret} too high — leverage not fixed"
        expected = (1.02 ** 5) - 1.0
        assert abs(cum_ret - expected) < 1e-10

    def test_holding_period_1_gives_full_weight(self):
        """With holding_period=1, no overlap → weight=1.0 → full return."""
        batch = _make_batch("20240102", 0.10)
        ec = build_equity_curve([batch], holding_period=1)
        assert abs(ec["weighted_batch_return"].iloc[0] - 0.10) < 1e-10
        assert abs(ec["cumulative_return"].iloc[0] - 1.10) < 1e-10

    def test_negative_returns_not_amplified(self):
        """Negative batch returns should be de-levered, not amplified."""
        batches = [_make_batch(f"2024010{i+1}", -0.10) for i in range(5)]
        ec = build_equity_curve(batches, holding_period=5)
        cum_ret = float(ec["cumulative_return"].iloc[-1]) - 1.0

        # Without fix: cum = (0.90)^5 - 1 ≈ -41%
        # With fix: cum = (0.98)^5 - 1 ≈ -9.6%
        assert cum_ret > -0.15, f"Cumulative {cum_ret} too negative — leverage not fixed"
        expected = (0.98 ** 5) - 1.0
        assert abs(cum_ret - expected) < 1e-10

    def test_empty_batches(self):
        """Empty batches list → empty equity curve."""
        ec = build_equity_curve([], holding_period=5)
        assert ec.empty

    def test_batch_with_none_return(self):
        """Batch with net_return=None → treated as 0.0."""
        batch = Batch(signal_date="20240102", entry_date="20240103", planned_exit_date="20240109")
        # No closed positions → net_return is None
        ec = build_equity_curve([batch], holding_period=5)
        assert abs(ec["weighted_batch_return"].iloc[0] - 0.0) < 1e-10
        assert abs(ec["cumulative_return"].iloc[0] - 1.0) < 1e-10


class TestSummaryBatchWeight:

    def test_summary_contains_batch_weight(self):
        """compute_summary should report batch_weight."""
        batches = [_make_batch("20240102", 0.05)]
        ec = build_equity_curve(batches, holding_period=5)
        plog = build_position_log(batches)
        summary = compute_summary(ec, batches, plog)
        assert "batch_weight" in summary
        assert abs(summary["batch_weight"] - 0.2) < 1e-2

    def test_summary_cumulative_matches_equity_curve(self):
        """Summary cumulative_return should match equity_curve last value - 1."""
        batches = [_make_batch(f"2024010{i+1}", 0.05) for i in range(5)]
        ec = build_equity_curve(batches, holding_period=5)
        plog = build_position_log(batches)
        summary = compute_summary(ec, batches, plog)
        ec_cum = float(ec["cumulative_return"].iloc[-1]) - 1.0
        assert abs(summary["cumulative_return"] - ec_cum) < 1e-6
