# Research Log

## Entry 1: Batch 1A — Project Skeleton + Mock Data + Labels

**Date**: 2026-04-30
**Batch**: 1A
**Status**: completed
**Data Source**: synthetic (mock, seed=42)
**Mode**: smoke

### What was done

1. Created project skeleton with modular structure.
2. Implemented mock/synthetic data generator covering Batch 1A boundary cases.
3. Implemented trading calendar utility (trading-day-only offsets, no natural days).
4. Implemented forward return labels: T+1 open to T+5 close, using adj_factor at both endpoints.
5. Implemented ranking labels: label_rank_pct, label_quantile (0..4), group_id, group_size.
6. Implemented minimal CLI: `init`, `generate-mock-data`, `build-labels`.
7. Wrote and passed tests: `test_mock_data_contract.py`, `test_label_forward_return.py`.

### Key Design Decisions

- **Forward return formula**: `close_exit * adj_exit / (open_entry * adj_entry) - 1`
  Uses two-endpoint adjusted prices, NOT a single normalized price series.
- **label_quantile direction**: Higher value = better future return (0=worst, 4=best).
- **Trading calendar**: All T+N offsets use market trading days. Weekends and holidays skipped.
- **LightGBM**: Optional dependency; will not block Batch 1A/1B.
- **Missing labels**: If entry open or exit close is NaN, forward_return is NaN (not filled).

### Known Limitations

1. No real Tushare data download yet.
2. No universe (as-of) filtering yet (Batch 1B).
3. No features, dataset, model, evaluation, or backtest (future batches).
4. Industry field uses current caliber (historical risk).
5. ST/risk_flags not implemented.
6. data_snapshot.json is minimal.

### Next Steps

→ Batch 1B: as-of universe builder, data validation, schema, risk_flags_provider, snapshot.

---

## Entry 2: Batch 1B — As-of Universe + Data Validation + Snapshot

**Date**: 2026-04-30
**Batch**: 1B
**Status**: completed
**Data Source**: synthetic (mock, seed=42)
**Mode**: smoke

### What was done

1. **Data schema** (`data/schema.py`): Defined schemas for all 6 tables (stock_basic, trade_cal, daily, adj_factor, daily_basic, risk_flags).
2. **Data validators** (`data/validators.py`): Schema validation, date format checks, trade_cal integrity, stock_basic consistency.
3. **Data catalog** (`data/data_catalog.py`): Table registry with per-file metadata (row counts, date ranges, ts_code counts).
4. **Snapshots** (`data/snapshots.py`): Enhanced `data_snapshot.json` builder with per-file column_count, date stats, ts_code stats.
5. **Universe builder** (`universe/builder.py`): As-of stock pool construction with configurable filters.
6. **Filters** (`universe/filters.py`): Exchange filter (BSE excluded), as-of listing, min listing days (IPO), has-daily-data.
7. **Risk flags provider** (`universe/risk_flags.py`): Historical ST/risk-flag interval filtering with `warn_and_disable` / `fail` / `ignore` modes.
8. **Mock data expanded**: Added 3 new boundary stocks (IPO<120d, BSE, ST) and `risk_flags.parquet`.
9. **CLI**: Added `validate-data` and `build-universe` commands.
10. **Tests**: 32 tests in `test_universe_asof.py`, all passed.

### Key Design Decisions

- **Survivorship bias prevention**: Universe uses `list_date` / `delist_date` as-of, NEVER current active list.
- **ST filtering**: Only with reliable historical interval data. `warn_and_disable` mode when no data available — NEVER backfills from current stock names.
- **IPO filter**: Counts trading days (not natural days) since `list_date` using the trading calendar.
- **BSE**: Excluded by default via `exclude_bse=true` config.
- **Calendar enhancement**: `count_trading_days_since()` now handles `ref_date` before calendar start (returns conservative lower bound).

### Test Coverage (32 tests)

- Exchange filter (3): SSE/SZSE included, BSE excluded/configurable
- Listed as-of (6): Before/after list_date, before/after delist_date, null delist
- Min listing days (4): Established stock, new IPO excluded, configurable threshold
- Risk flags provider (7): ST interval, outside interval, warn_and_disable, fail, disabled, no backfill, summary
- Universe builder (10): BSE excluded, delisted, IPO<120d, ST during/outside period, list_date, survivorship, range build, structure, summary
- No survivorship bias (2): Delisted stock in historical pool, ST not backfilled from name

### Metrics

- **80 tests total** (48 Batch 1A + 32 Batch 1B), all passed
- Universe: 23 stocks → 19 after filters (BSE, ST, IPO excluded)
- 778 (date, stock) entries across 41 trading days in May-Jun 2024

### Known Limitations

1. No real Tushare data download yet.
2. Only 1 synthetic ST interval — real research needs reliable historical source.
3. No features, dataset, model, evaluation, or backtest.
4. Industry field uses current caliber (historical risk).
5. `filter_min_listing_days` iterates stock rows — may need optimization for large universes.
6. No full `data_snapshot.json` fields (schema_hash, content_hash, API params, git hash) — TODO Batch 2+.

### Next Steps

→ Batch 2: Features (price/volume), dataset builder, time split, processors, no-future-leakage tests.

---

## Entry 3: Batch 2 — Features + Dataset + Time Split + Processors

**Date**: 2026-04-30
**Batch**: 2
**Status**: completed
**Data Source**: synthetic (mock, seed=42)
**Mode**: smoke

### What was done

1. **Feature engineering** — 30 transparent daily features:
   - Momentum: ret_1d/3d/5d/10d/20d/60d (6)
   - Reversal: short_reversal_1d/5d (2)
   - Volatility: realized_vol_5d/10d/20d (3)
   - Volume/Liquidity: volume_z_20d, amount_z_20d, turnover_rate, turnover_rate_5d/20d_mean, log_amount, log_total_mv, log_circ_mv (8)
   - Price shape: close_to_open, high_low_range, close_to_high/low, ma5/10/20/60_ratio (8)
   - Valuation: pb, pe_ttm, ps_ttm (3)

2. **Adjusted prices**: `adjusted_close = close * adj_factor` for momentum/vol/MA.
   Volume/amount/turnover/valuation kept in original caliber.

3. **feature_metadata.json**: All 30 features with source_table, lookback_window,
   max_required_date_relative_to_T (always ≤ 0), requires_fit, historical_caliber_risk.

4. **Dataset builder**: Merges universe × features × labels.

5. **Time splitter**: Fixed split (train ≤ 2020-12-31, valid 2021–2022, test ≥ 2023).
   Auto-split fallback when data doesn't span configured dates.

6. **Train-only processor**: Imputation (none/train_median/cross_sectional_median),
   scaling (none/train_zscore), category encoding with unseen → -1.
   Processor state serialized via joblib.

7. **Tests**: 37 tests across 3 files, all passed.

### Key Design Decisions

- **Minimal imputation**: Default `impute_strategy="none"` — LightGBM handles NaN natively.
- **No center rolling**: `safe_rolling()` enforces `center=False`.
- **Auto-split fallback**: When smoke data (2024 only) can't cover 2020-2023 split, auto-splits proportionally.
- **forward_return guard**: Pipeline raises `ValueError` if forward_return leaks into features.
- **Industry excluded by default**: `include_industry: false` due to historical caliber risk.

### Known Limitations

1. No real Tushare data download yet.
2. Smoke data auto-splits (small train/valid/test) — not representative.
3. No feature interaction or non-linear transforms.
4. `filter_min_listing_days` still iterates rows.
5. No model, evaluation, or backtest.

### Next Steps

→ Batch 3: Baseline models + LGBMRanker/classifier fallback + evaluation + report.

---

## Entry: lgbm_ranker_smoke_20260501_003957

**Date**: 2026-05-01 00:39 UTC
**Model**: lgbm_ranker
**Status**: completed
**Data Source**: synthetic
**Mode**: smoke

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | 0.0943 |
| ICIR | 0.4328 |
| IC positive ratio | 0.6667 |
| NDCG mean | 0.6880 |
| Top-bottom spread | 0.0092 |
| Top Q return | 0.0073 |
| Precision@Top10% | 0.3333 |

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_003957/`
- Full report: `experiments/runs/lgbm_ranker_smoke_20260501_003957/report.md`
- Data source: **synthetic** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.

---

## Entry 5: Batch 4 — Lightweight Research Backtest

**Date**: 2026-04-30
**Batch**: 4
**Status**: completed
**Data Source**: synthetic (mock, seed=42)
**Mode**: smoke
**Source Run**: lgbm_ranker_smoke_20260501_003957

### Hypothesis

Backtest the LGBMRanker predictions using overlapping batches: T-day signal → T+1 open buy top-10 → T+5 close sell, with execution rules for suspension, price limits, and sell delay.

### Implementation

- `backtest/costs.py`: Transaction cost model (commission + stamp tax + slippage)
- `backtest/execution.py`: Tradability checks (suspension, limit-up/down, sell delay)
- `backtest/portfolio.py`: Overlapping batch management, equity curve, position log
- `backtest/simulator.py`: Main simulation loop
- `workflow/backtest.py`: Workflow orchestrator
- `cli.py`: `backtest` command added
- `tests/test_backtest_execution_rules.py`: 36 tests
- Mock generator updated: 2 new boundary stocks (limit-up 600800.SH, limit-down 600900.SH)

### Test Results

- `test_backtest_execution_rules.py`: **36 passed** ✅
- Total project tests: **175 passed**, 0 failed

### Smoke Backtest Metrics (Test Period)

| Metric | Value |
|--------|-------|
| Total batches | 9 |
| Cumulative return | 0.0691 |
| Annual return | 0.4494 |
| Volatility | 0.0895 |
| Max drawdown | -0.0134 |
| Win rate | 0.6667 |
| Avg holding return | 0.007521 |
| Skipped buys | 0 |
| Delayed sells | 0 |
| Unresolved | 0 |
| Benchmark | N/A |

### Execution Config

| Parameter | Value |
|-----------|-------|
| top_k | 10 |
| holding_period | 5 |
| enforce_price_limit | false |
| skip_untradable_buy | true |
| use_next_candidate | false |
| max_sell_delay_days | 3 |
| commission_rate | 0.0003 |
| stamp_tax_rate | 0.001 |
| slippage_bps | 5 |

### Notes

- Artifacts saved to: `experiments/runs/lgbm_ranker_smoke_20260501_003957/`
- Data source: **synthetic** — results have NO investment significance.
- No skipped buys or delayed sells in smoke data (boundary scenarios tested via unit tests).
- All cost assumptions are research defaults — NOT real trading costs.

### Next Steps

→ Batch 5: `iterate-once` command, experiment registry closedloop, single-hypothesis iteration, accepted/rejected/needs_review/smoke_only status.

---

## Entry: lgbm_ranker_smoke_20260501_011203

**Date**: 2026-05-01 01:12 UTC
**Model**: lgbm_ranker
**Status**: completed
**Data Source**: synthetic
**Mode**: smoke

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | -0.1224 |
| ICIR | -0.5548 |
| IC positive ratio | 0.2222 |
| NDCG mean | 0.5797 |
| Top-bottom spread | -0.0219 |
| Top Q return | -0.0043 |
| Precision@Top10% | 0.1667 |

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_011203/`
- Full report: `experiments/runs/lgbm_ranker_smoke_20260501_011203/report.md`
- Data source: **synthetic** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.

---

## Iteration: lgbm_ranker_smoke_20260501_011209

**Date**: 2026-05-01 01:12 UTC
**Hypothesis**: `increase_n_estimators` — Increasing LGBMRanker n_estimators from 200 to 400 may improve ranking quality by allowing the model to learn more complex patterns.
**Implementation**: model.lgbm_params.n_estimators: 200 → 400
**Status**: smoke_only
**Outcome**: degraded
**Data Source**: synthetic

### Metrics Comparison (Test)

| Metric | Before | After | Delta |
|--------|--------|-------|-------|
| ic_mean | 0.0943 | -0.1418 | -0.2362 |
| icir | 0.4328 | -0.5773 | -1.0101 |
| ndcg_mean | 0.6880 | 0.5722 | -0.1158 |
| top_bottom_spread | 0.0092 | -0.0249 | -0.0341 |
| top_q_return | 0.0073 | -0.0079 | -0.0151 |
| precision_at_top | 0.3333 | 0.1667 | -0.1667 |

### Backtest Summary

| Metric | Value |
|--------|-------|
| cumulative_return | -0.0155 |
| annual_return | -0.0829 |
| max_drawdown | -0.0527 |
| win_rate | 0.4444 |

### Leakage Risk Assessment

Low — same feature set, same time split, same pipeline.

### Next Action

Metrics degraded with 'increase_n_estimators'. Revert this change. Try the next hypothesis from the pool.

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_011209/`
- Data source: **synthetic** — results have NO investment significance.

---

## Entry: lgbm_ranker_smoke_20260501_013156

**Date**: 2026-05-01 01:31 UTC
**Model**: lgbm_ranker
**Status**: completed
**Data Source**: synthetic
**Mode**: smoke

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | -0.1224 |
| ICIR | -0.5548 |
| IC positive ratio | 0.2222 |
| NDCG mean | 0.5797 |
| Top-bottom spread | -0.0219 |
| Top Q return | -0.0043 |
| Precision@Top10% | 0.1667 |

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_013156/`
- Full report: `experiments/runs/lgbm_ranker_smoke_20260501_013156/report.md`
- Data source: **synthetic** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.

---

## Entry: lgbm_ranker_smoke_20260501_013705

**Date**: 2026-05-01 01:37 UTC
**Model**: lgbm_ranker
**Status**: completed
**Data Source**: tushare
**Mode**: smoke

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | -0.0177 |
| ICIR | -0.0823 |
| IC positive ratio | 0.5556 |
| NDCG mean | 0.5672 |
| Top-bottom spread | -0.0076 |
| Top Q return | -0.0163 |
| Precision@Top10% | 0.1852 |

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_013705/`
- Full report: `experiments/runs/lgbm_ranker_smoke_20260501_013705/report.md`
- Data source: **tushare** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.

---

## Iteration: lgbm_ranker_smoke_20260501_013713

**Date**: 2026-05-01 01:37 UTC
**Hypothesis**: `reduce_learning_rate` — Reducing learning_rate from 0.05 to 0.02 may reduce overfitting and improve test-set IC stability.
**Implementation**: model.lgbm_params.learning_rate: 0.05 → 0.02
**Status**: smoke_only
**Outcome**: degraded
**Data Source**: synthetic

### Metrics Comparison (Test)

| Metric | Before | After | Delta |
|--------|--------|-------|-------|
| ic_mean | 0.0943 | 0.0215 | -0.0728 |
| icir | 0.4328 | 0.0967 | -0.3361 |
| ndcg_mean | 0.6880 | 0.5960 | -0.0920 |
| top_bottom_spread | 0.0092 | -0.0068 | -0.0160 |
| top_q_return | 0.0073 | -0.0149 | -0.0221 |
| precision_at_top | 0.3333 | 0.2130 | -0.1204 |

### Backtest Summary

| Metric | Value |
|--------|-------|
| cumulative_return | -0.6026 |
| annual_return | -0.5745 |
| max_drawdown | -0.6015 |
| win_rate | 0.4074 |

### Leakage Risk Assessment

Low — same feature set, same time split, same pipeline.

### Next Action

Metrics degraded with 'reduce_learning_rate'. Revert this change. Try the next hypothesis from the pool.

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_013713/`
- Data source: **synthetic** — results have NO investment significance.

---

## Entry: lgbm_ranker_smoke_20260501_021256

**Date**: 2026-05-01 02:12 UTC
**Model**: lgbm_ranker
**Status**: completed
**Data Source**: synthetic
**Mode**: smoke

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | -0.1224 |
| ICIR | -0.5548 |
| IC positive ratio | 0.2222 |
| NDCG mean | 0.5797 |
| Top-bottom spread | -0.0219 |
| Top Q return | -0.0043 |
| Precision@Top10% | 0.1667 |

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_021256/`
- Full report: `experiments/runs/lgbm_ranker_smoke_20260501_021256/report.md`
- Data source: **synthetic** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.

---

## Entry: lgbm_ranker_smoke_20260501_021808

**Date**: 2026-05-01 02:18 UTC
**Model**: lgbm_ranker
**Status**: completed
**Data Source**: tushare
**Mode**: smoke

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | -0.0177 |
| ICIR | -0.0823 |
| IC positive ratio | 0.5556 |
| NDCG mean | 0.5672 |
| Top-bottom spread | -0.0076 |
| Top Q return | -0.0163 |
| Precision@Top10% | 0.1852 |

### Notes

- Run directory: `experiments/runs/lgbm_ranker_smoke_20260501_021808/`
- Full report: `experiments/runs/lgbm_ranker_smoke_20260501_021808/report.md`
- Data source: **tushare** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.
