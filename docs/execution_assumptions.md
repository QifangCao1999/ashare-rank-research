# Execution Assumptions

> This document records all trading execution assumptions used in the research.
> All assumptions are for RESEARCH PURPOSES ONLY — not suitable for live trading.

## Signal Timing

- Signal generated at: T close (after market close)
- T-day data available: open, high, low, close, volume, amount, daily_basic

## Entry

- Entry date: T+1 (next trading day in market calendar)
- Entry price: T+1 open
- Entry adjusted price: `open_T+1 * adj_factor_T+1`

## Exit

- Exit date: T+5 (5th trading day after T in market calendar)
- Exit price: T+5 close
- Exit adjusted price: `close_T+5 * adj_factor_T+5`

## Forward Return

```
forward_return_1o_5c = (close_T+5 * adj_T+5) / (open_T+1 * adj_T+1) - 1
```

## Missing Data Handling (Labels)

- If T+1 open is missing (NaN) → label = NaN, sample excluded from ranking
- If T+5 close is missing (NaN) → label = NaN, sample excluded from ranking
- No forced filling of missing prices

## Portfolio Construction (Batch 4, updated Hardening Sprint)

- **Overlapping batches**: Each signal date opens a new batch of top-K positions.
- **Holding period**: 5 trading days (configurable).
- Up to 5 batches coexist simultaneously.
- **Equal-weight** within each batch.
- **Batch weight** = 1 / holding_period (default 1/5 = 20% per batch).
- Portfolio return per batch = batch_net_return × batch_weight.
- Cumulative return = ∏ (1 + weighted_batch_return).
- This ensures gross capital exposure ≈ 100% when all holding_period batches overlap,
  eliminating the previous hidden N× leverage issue.

## Buy Execution Rules (Batch 4)

| Condition | Action | Config Key |
|-----------|--------|------------|
| T+1 open is NaN / no data | Skip buy | `skip_untradable_buy` (default: true) |
| Limit-up (一字涨停) on T+1 | Skip buy (if enforced) | `enforce_price_limit` (default: false) |
| Buy failed | Use next candidate (optional) | `use_next_candidate` (default: false) |

### Limit-Up Detection

Heuristic: `pct_chg >= threshold * 100` AND one-tick pattern (`open ≈ close ≈ high ≈ low`).
Default threshold: 9.8% (main board ~10%).

## Sell Execution Rules (Batch 4)

| Condition | Action | Config Key |
|-----------|--------|------------|
| T+5 close is NaN / no data | Delay to next trading day | `max_sell_delay_days` (default: 3) |
| Limit-down (一字跌停) on exit | Delay to next trading day (if enforced) | `enforce_price_limit` |
| Max delay exceeded | Mark as **unresolved** | Must be recorded in report |

### Limit-Down Detection

Heuristic: `pct_chg <= -threshold * 100` AND one-tick pattern.

## Transaction Costs (Batch 4, research assumption)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `commission_rate` | 0.03% (0.0003) | Both buy and sell sides |
| `stamp_tax_rate` | 0.1% (0.001) | Sell side only |
| `slippage_bps` | 5 | Research assumption |

**Cost formula:**
```
effective_buy_price = entry_price * (1 + commission + slippage_bps/10000)
effective_sell_price = exit_price * (1 - commission - stamp_tax - slippage_bps/10000)
net_return = (1 + gross_return) * (1 - sell_cost) / (1 + buy_cost) - 1
```

⚠️ These defaults are simplified research assumptions, NOT real trading costs.

## Price Limits

- `enforce_price_limit`: false (default)
- When enabled:
  - Limit-up (一字涨停): cannot buy → skip or use next candidate
  - Limit-down (一字跌停): cannot sell → delay to next trading day
  - Different boards (创业板/科创板/ST) have different limits — **simplified in v1** (single threshold)

## Backtest Output Metrics

- Equity curve (cumulative return per batch)
- Annual return
- Volatility (annualised)
- Max drawdown
- Win rate (batch level)
- Average holding return
- Number of skipped buys
- Number of delayed sells
- Unresolved positions count
- Benchmark comparison: **not implemented** (no benchmark data loaded)

## Not Implemented Yet

- Tick-level slippage
- Volume participation rate limits
- Board-specific price limit rules (创业板 20%, 科创板 20%, ST 5%)
- Intraday execution
- Margin trading / short selling
- Benchmark index data (沪深300 / 中证全A)
- Impact cost model
