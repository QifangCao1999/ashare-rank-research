"""Data schema definitions for all core tables.

Each schema is a dict mapping column name → expected pandas dtype category.
Used by validators to check parquet files match expectations.

Schema categories:
  - "str"   : object/string columns
  - "int"   : integer columns (int64 or nullable Int64)
  - "float" : float64 columns (may contain NaN)
  - "str?"  : string column that may be null/None
"""

from __future__ import annotations

from typing import Any

# ── Core table schemas ──────────────────────────────────────────────────

STOCK_BASIC_SCHEMA: dict[str, str] = {
    "ts_code": "str",
    "symbol": "str",
    "name": "str",
    "area": "str",
    "industry": "str",
    "market": "str",
    "exchange": "str",
    "list_status": "str",
    "list_date": "str",
    "delist_date": "str?",
}

TRADE_CAL_SCHEMA: dict[str, str] = {
    "exchange": "str",
    "cal_date": "str",
    "is_open": "int",
    "pretrade_date": "str?",
}

DAILY_SCHEMA: dict[str, str] = {
    "ts_code": "str",
    "trade_date": "str",
    "open": "float",
    "high": "float",
    "low": "float",
    "close": "float",
    "pre_close": "float",
    "change": "float",
    "pct_chg": "float",
    "vol": "float",
    "amount": "float",
}

ADJ_FACTOR_SCHEMA: dict[str, str] = {
    "ts_code": "str",
    "trade_date": "str",
    "adj_factor": "float",
}

DAILY_BASIC_SCHEMA: dict[str, str] = {
    "ts_code": "str",
    "trade_date": "str",
    "turnover_rate": "float",
    "turnover_rate_f": "float",
    "volume_ratio": "float",
    "pe": "float",
    "pe_ttm": "float",
    "pb": "float",
    "ps": "float",
    "ps_ttm": "float",
    "total_share": "float",
    "float_share": "float",
    "free_share": "float",
    "total_mv": "float",
    "circ_mv": "float",
}

RISK_FLAGS_SCHEMA: dict[str, str] = {
    "ts_code": "str",
    "start_date": "str",
    "end_date": "str",
    "risk_type": "str",
    "source": "str",
}


# ── Schema registry ────────────────────────────────────────────────────

TABLE_SCHEMAS: dict[str, dict[str, str]] = {
    "stock_basic": STOCK_BASIC_SCHEMA,
    "trade_cal": TRADE_CAL_SCHEMA,
    "daily": DAILY_SCHEMA,
    "adj_factor": ADJ_FACTOR_SCHEMA,
    "daily_basic": DAILY_BASIC_SCHEMA,
    "risk_flags": RISK_FLAGS_SCHEMA,
}


def get_schema(table_name: str) -> dict[str, str]:
    """Return the schema for a given table name, or raise KeyError."""
    if table_name not in TABLE_SCHEMAS:
        raise KeyError(
            f"Unknown table '{table_name}'. Known tables: {list(TABLE_SCHEMAS.keys())}"
        )
    return TABLE_SCHEMAS[table_name]


def required_columns(table_name: str) -> list[str]:
    """Return the list of required columns (non-nullable) for a table."""
    schema = get_schema(table_name)
    return [col for col, dtype in schema.items() if not dtype.endswith("?")]
