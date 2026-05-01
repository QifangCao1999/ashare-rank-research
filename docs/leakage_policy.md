# Data Leakage Policy

> This document defines the anti-leakage rules for the A-Share Rank Research project.
> All contributors and automated agents MUST comply.

## P0 Rules (Never Violate)

1. **No future features**: T-day features must use only data available at T close.
   No T+1 or later information may enter the feature matrix.

2. **No survivorship bias**: The stock universe at time T must reflect only stocks
   that were listed and not yet delisted as of T. Using the current list of
   active stocks to look back into history is FORBIDDEN.

3. **No current-state ST backfill**: Current ST/risk-warning status or current
   stock names MUST NOT be used to infer historical ST status. Historical ST
   filtering requires a reliable historical risk-flag data source.

4. **Label dates use trading calendar**: Entry date = T+1 (trading day),
   exit date = T+5 (trading day). Natural day offsets are NEVER used.

5. **forward_return_1o_5c is NOT a regression target**: This field is used only
   for label generation, ranking labels, evaluation (RankIC, group returns),
   and backtest attribution. It must NEVER be used as an MSE/MAE regression target.

6. **Train-only fit**: All processors (scalers, imputers, encoders, PCA, etc.)
   that require fitting must be fit on the training set only. They are then used
   to transform validation and test sets WITHOUT updating fitted parameters.

7. **Time-based split only**: No random splits. Train/valid/test must be
   separated by time boundaries, with train < valid < test in chronological order.

8. **Cross-sectional standardization**: Allowed per-trade_date within the pool
   of stocks available that day, but MUST NOT use future dates.

## Tushare Token Security

- Token is read from `TUSHARE_TOKEN` environment variable only.
- Token MUST NOT appear in: code, logs, reports, tests, git history.
- The `TokenFilter` log filter redacts anything matching a 32+ hex pattern.

## Historical Caliber Risks

- `stock_basic.industry` is current-caliber; experiments using it must note
  "historical caliber risk" in reports.
- `stock_basic.name` is current-state; MUST NOT be used for historical ST detection.

## Batch Implementation Status

| Check | Status |
|-------|--------|
| Label uses trading calendar | ✅ Batch 1A |
| Entry/exit adj_factor formula | ✅ Batch 1A |
| Missing entry open → NaN label | ✅ Batch 1A |
| Missing exit close → NaN label | ✅ Batch 1A |
| Universe as-of filtering (list_date / delist_date) | ✅ Batch 1B |
| IPO < 120 days exclusion | ✅ Batch 1B |
| BSE default exclusion | ✅ Batch 1B |
| ST historical filter (with risk_flags data) | ✅ Batch 1B |
| ST warn_and_disable when no history | ✅ Batch 1B |
| No current-name ST backfill | ✅ Batch 1B |
| Data schema validation | ✅ Batch 1B |
| Train-only processor fit | ✅ Batch 2 |
| Feature max date ≤ T | ✅ Batch 2 |
| No random split | ✅ Batch 2 |
| Rolling center=False enforced | ✅ Batch 2 |
| forward_return not in features | ✅ Batch 2 |
| Category encoder unseen → -1 | ✅ Batch 2 |
| Processor state serializable | ✅ Batch 2 |
