# Data Status

> Updated: Batch 4 completion (2026-04-30)

## Current Data Source

**data_source = synthetic** (mock generator, seed=42)

⚠️ This is synthetic data. It is NOT suitable for real trading or investment advice.

## API Interface Status

| Interface | Status | Notes |
|-----------|--------|-------|
| stock_basic | ✅ Mock | 25 synthetic stocks (20 SSE + 5 SZSE + 1 BSE + 5 boundary) |
| trade_cal | ✅ Mock | 2024-01-01 to 2024-06-30 + padding |
| daily | ✅ Mock | Synthetic OHLCV with boundary cases |
| adj_factor | ✅ Mock | Includes one ex-rights event |
| daily_basic | ✅ Mock | Includes missing-data scenario |
| risk_flags | ✅ Mock | 1 ST interval (600700.SH, 2024-02-01~2024-04-30) |
| moneyflow_ths | ❌ Not implemented | Optional, future batch |

## Data Validation

All 6 tables pass schema validation via `validate-data` CLI command:
- stock_basic: OK
- trade_cal: OK (no weekends marked open)
- daily: OK
- adj_factor: OK
- daily_basic: OK
- risk_flags: OK (with semantic clarification — see below)

### risk_flags Semantic Clarification (Hardening Sprint)

- **Empty risk_flags table**: "OK" from validator now includes a WARNING explaining
  that empty risk_flags means "ST history is unknown", NOT "no stocks are ST".
- When risk_flags is empty, `validate-data` outputs:
  > `risk_flags: WARNING — risk_flags table is EMPTY. ST filter will be auto-disabled.`
- The `st_filter_status` in reports now distinguishes:
  - `risk_flags_source_present`: whether historical data was provided
  - `st_filter_active`: whether filtering is actually applied
  - `if_missing_st_history`: configured fallback behaviour

## Universe Status

Universe built with Batch 1B filters:
- **Exchanges**: SSE, SZSE (BSE excluded)
- **Min listing days**: 120 trading days
- **ST filter**: Enabled with synthetic historical data
- **Result**: 19 unique stocks, 41 trading days, 778 entries (in 2024 range)

## Known Data Quality Issues

1. **Industry field**: Static/current caliber — historical caliber risk.
2. **ST/risk_flags**: Only 1 synthetic interval. Real research needs reliable historical source.
3. **Benchmark index**: Not implemented.
4. **daily_basic**: Missing for 600500.SH on 2024-03-01 to 2024-03-10 (by design).
5. **Real Tushare download**: Not implemented yet (future batches).

## Feature Pipeline Status (Batch 2)

- **30 features** computed: momentum (6), reversal (2), volatility (3), volume/liquidity (8), price shape (8), valuation (3)
- All rolling features use center=False, lookback-only data
- forward_return_1o_5c verified NOT in feature matrix
- Industry field not included by default (historical caliber risk)
- daily_basic valuation fields (pb, pe_ttm, ps_ttm) kept in original caliber
- feature_metadata.json generated with source_table, lookback_window, historical_caliber_risk

## Dataset Split Status (Batch 2)

- Smoke data (2024 only) auto-splits: train (24d) / valid (8d) / test (9d)
- No random split — chronological time boundaries only
- Processor fits on train only, transforms valid/test without state update

## Suitability

- ✅ Suitable for: smoke testing, pipeline validation, unit tests
- ❌ NOT suitable for: research conclusions, investment decisions, real trading

## Model Training Status (Batch 3)

- **LGBMRanker** fitted: 455 train samples, 24 groups, 30 features
- LightGBM 4.6.0 available — no fallback needed
- Validation set used during training (152 samples, 8 dates)
- Model outputs `score` for cross-sectional ranking — NOT "predicted return"
- forward_return_1o_5c used ONLY in evaluation (RankIC, group returns) — NEVER as model target
- label_quantile (0..4) used as ranking label, higher = better future return

## Evaluation Status (Batch 3)

- Evaluated on train/valid/test splits
- Test IC mean: ~0.094, ICIR: ~0.433, NDCG: ~0.688
- ⚠️ Synthetic data — metrics have NO investment significance
- All artifacts saved: config, data_snapshot, metrics, predictions, report, model, environment

## Backtest Status (Batch 4, updated Hardening Sprint)

- Lightweight research backtester implemented
- 9 signal dates backtested (test period)
- 90 position entries (10 per batch × 9 batches)
- Top-K=10, holding period=5 trading days, equal-weight
- Transaction costs: commission 0.03% both sides + stamp tax 0.1% sell side + 5bps slippage
- Default: enforce_price_limit=false, skip_untradable_buy=true, use_next_candidate=false
- **Leverage fix applied**: each batch weight = 1/holding_period (20%), no hidden leverage
- Cumulative return: ~-0.65% (smoke data after fix, NO investment significance)
- Win rate: ~66.7%
- Max drawdown: ~-1.4%
- batch_weight: 0.2 (confirmed in summary)
- Skipped buys: 0, Delayed sells: 0, Unresolved: 0
- Benchmark: N/A (no index data loaded)
- ⚠️ Synthetic data — backtest results have NO investment significance

## Batch 4 Boundary Cases

- ✅ Limit-up (一字涨停) stock: 600800.SH (injected on 20240401, 20240402)
- ✅ Limit-down (一字跌停) stock: 600900.SH (injected on 20240401, 20240402)
- ✅ Sell delay scenario: 600500.SH exit close missing → delay tested
- ✅ Suspension buy failure: 600400.SH open missing → buy skip tested
