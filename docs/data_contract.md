# Data Contract

> Defines the expected schema and quality requirements for all data tables.

## Core Tables

### stock_basic
Source: Tushare `stock_basic` / Mock generator
| Column | Type | Required | Notes |
|--------|------|----------|-------|
| ts_code | str | ✅ | Format: XXXXXX.SH/SZ |
| symbol | str | ✅ | |
| name | str | ✅ | Current name ⚠️ NOT for ST detection |
| area | str | ✅ | |
| industry | str | ✅ | Current caliber ⚠️ historical risk |
| market | str | ✅ | 主板/创业板/科创板 |
| exchange | str | ✅ | SSE/SZSE/BSE |
| list_status | str | ✅ | L=listed, D=delisted |
| list_date | str | ✅ | YYYYMMDD |
| delist_date | str | ❌ | YYYYMMDD or null (null=still listed) |

### trade_cal
Source: Tushare `trade_cal` / Mock generator
| Column | Type | Required | Notes |
|--------|------|----------|-------|
| exchange | str | ✅ | SSE |
| cal_date | str | ✅ | YYYYMMDD |
| is_open | int | ✅ | 0=closed, 1=trading |
| pretrade_date | str | ❌ | Previous trading day |

### daily
Source: Tushare `daily` / Mock generator
| Column | Type | Required | Notes |
|--------|------|----------|-------|
| ts_code | str | ✅ | |
| trade_date | str | ✅ | YYYYMMDD |
| open | float | ✅ | NaN = suspended |
| high | float | ✅ | |
| low | float | ✅ | |
| close | float | ✅ | NaN = suspended |
| pre_close | float | ✅ | |
| change | float | ✅ | |
| pct_chg | float | ✅ | |
| vol | float | ✅ | |
| amount | float | ✅ | |

### adj_factor
Source: Tushare `adj_factor` / Mock generator
| Column | Type | Required | Notes |
|--------|------|----------|-------|
| ts_code | str | ✅ | |
| trade_date | str | ✅ | YYYYMMDD |
| adj_factor | float | ✅ | Must be > 0 |

### daily_basic
Source: Tushare `daily_basic` / Mock generator
| Column | Type | Required | Notes |
|--------|------|----------|-------|
| ts_code | str | ✅ | |
| trade_date | str | ✅ | YYYYMMDD |
| turnover_rate | float | ❌ | |
| turnover_rate_f | float | ❌ | |
| volume_ratio | float | ❌ | |
| pe | float | ❌ | |
| pe_ttm | float | ❌ | |
| pb | float | ❌ | |
| ps | float | ❌ | |
| ps_ttm | float | ❌ | |
| total_share | float | ❌ | |
| float_share | float | ❌ | |
| free_share | float | ❌ | |
| total_mv | float | ❌ | |
| circ_mv | float | ❌ | |

## Date Format

All dates use **YYYYMMDD** string format (e.g., "20240102").

## Adjusted Price Convention

Tushare daily prices are UNADJUSTED. Adjusted prices must be computed as:
```
adjusted_price = price * adj_factor
```

Do NOT use pre-normalized forward-adjusted prices as historical features.
