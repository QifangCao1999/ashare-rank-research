"""Data validators — check schema, date formats, and basic integrity.

All validators return a list of ValidationIssue. Empty list = valid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.data.schema import TABLE_SCHEMAS, get_schema
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)

_DATE_RE = re.compile(r"^\d{8}$")


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationIssue:
    table: str
    severity: Severity
    message: str


def validate_schema(
    df: pd.DataFrame,
    table_name: str,
) -> list[ValidationIssue]:
    """Check that *df* has all required columns for *table_name*.

    - Missing required columns → ERROR.
    - Missing optional (nullable) columns → WARNING.
    - Extra columns are allowed (INFO).
    """
    issues: list[ValidationIssue] = []
    schema = get_schema(table_name)
    df_cols = set(df.columns)
    schema_cols = set(schema.keys())

    for col, dtype_hint in schema.items():
        is_optional = dtype_hint.endswith("?")
        if col not in df_cols:
            if is_optional:
                issues.append(
                    ValidationIssue(table_name, Severity.WARNING, f"Optional column '{col}' missing.")
                )
            else:
                issues.append(
                    ValidationIssue(table_name, Severity.ERROR, f"Required column '{col}' missing.")
                )

    extra = df_cols - schema_cols
    if extra:
        issues.append(
            ValidationIssue(table_name, Severity.INFO, f"Extra columns present: {sorted(extra)}")
        )

    return issues


def validate_date_format(
    df: pd.DataFrame,
    table_name: str,
    date_columns: list[str] | None = None,
) -> list[ValidationIssue]:
    """Check that date columns contain valid YYYYMMDD strings.

    If *date_columns* is None, auto-detect columns ending with '_date' or named 'cal_date'.
    """
    issues: list[ValidationIssue] = []

    if date_columns is None:
        date_columns = [
            c for c in df.columns
            if c.endswith("_date") or c == "cal_date"
        ]

    for col in date_columns:
        if col not in df.columns:
            continue
        # Skip all-null columns
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue
        # Check format
        bad = non_null[~non_null.astype(str).str.match(_DATE_RE)]
        if len(bad) > 0:
            sample = bad.head(3).tolist()
            issues.append(
                ValidationIssue(
                    table_name,
                    Severity.ERROR,
                    f"Column '{col}' has {len(bad)} rows with invalid YYYYMMDD format. "
                    f"Sample: {sample}",
                )
            )

    return issues


def validate_trade_cal(df: pd.DataFrame) -> list[ValidationIssue]:
    """Trade-calendar specific checks."""
    issues: list[ValidationIssue] = []

    # is_open must be 0 or 1
    if "is_open" in df.columns:
        bad = df[~df["is_open"].isin([0, 1])]
        if len(bad) > 0:
            issues.append(
                ValidationIssue("trade_cal", Severity.ERROR,
                                f"{len(bad)} rows have is_open not in {{0, 1}}.")
            )
        # Weekend trading days should not exist
        if "cal_date" in df.columns:
            cal_ts = pd.to_datetime(df["cal_date"], format="%Y%m%d", errors="coerce")
            weekend_open = df[(cal_ts.dt.weekday >= 5) & (df["is_open"] == 1)]
            if len(weekend_open) > 0:
                issues.append(
                    ValidationIssue("trade_cal", Severity.ERROR,
                                    f"{len(weekend_open)} weekend dates marked is_open=1.")
                )

    return issues


def validate_risk_flags(df: pd.DataFrame) -> list[ValidationIssue]:
    """Risk-flags specific checks — distinguish empty table semantics."""
    issues: list[ValidationIssue] = []

    if len(df) == 0:
        issues.append(
            ValidationIssue(
                "risk_flags",
                Severity.WARNING,
                "risk_flags table is EMPTY — no historical ST/risk-flag data available. "
                "ST filter will be auto-disabled (warn_and_disable). "
                "This does NOT mean 'no stocks are ST'; it means ST history is unknown.",
            )
        )
    else:
        # Basic integrity: check date ordering
        if "start_date" in df.columns and "end_date" in df.columns:
            bad_order = df[df["start_date"] > df["end_date"]]
            if len(bad_order) > 0:
                issues.append(
                    ValidationIssue(
                        "risk_flags",
                        Severity.ERROR,
                        f"{len(bad_order)} rows have start_date > end_date.",
                    )
                )
        n_stocks = df["ts_code"].nunique() if "ts_code" in df.columns else 0
        n_intervals = len(df)
        risk_types = df["risk_type"].unique().tolist() if "risk_type" in df.columns else []
        issues.append(
            ValidationIssue(
                "risk_flags",
                Severity.INFO,
                f"risk_flags: {n_intervals} intervals, {n_stocks} stocks, "
                f"risk_types={risk_types}. ST filter will be ACTIVE.",
            )
        )

    return issues


def validate_stock_basic(df: pd.DataFrame) -> list[ValidationIssue]:
    """Stock_basic specific checks."""
    issues: list[ValidationIssue] = []

    if "ts_code" in df.columns:
        dupes = df["ts_code"].duplicated().sum()
        if dupes > 0:
            issues.append(
                ValidationIssue("stock_basic", Severity.WARNING,
                                f"{dupes} duplicate ts_code values.")
            )

    if "list_date" in df.columns and "delist_date" in df.columns:
        has_both = df.dropna(subset=["list_date", "delist_date"])
        bad_order = has_both[has_both["list_date"] >= has_both["delist_date"]]
        if len(bad_order) > 0:
            issues.append(
                ValidationIssue("stock_basic", Severity.ERROR,
                                f"{len(bad_order)} stocks have list_date >= delist_date.")
            )

    return issues


def validate_table(
    df: pd.DataFrame,
    table_name: str,
) -> list[ValidationIssue]:
    """Run all applicable validations for a table.

    Returns a combined list of issues, sorted by severity.
    """
    issues: list[ValidationIssue] = []
    issues.extend(validate_schema(df, table_name))
    issues.extend(validate_date_format(df, table_name))

    if table_name == "trade_cal":
        issues.extend(validate_trade_cal(df))
    elif table_name == "stock_basic":
        issues.extend(validate_stock_basic(df))
    elif table_name == "risk_flags":
        issues.extend(validate_risk_flags(df))

    # Sort: errors first, then warnings, then info
    severity_order = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
    issues.sort(key=lambda x: severity_order[x.severity])

    return issues


def validate_all_tables(
    data_dir: Path,
    tables: list[str] | None = None,
) -> dict[str, list[ValidationIssue]]:
    """Validate all parquet files in *data_dir*.

    Parameters
    ----------
    data_dir : Path
        Directory containing parquet files named ``{table_name}.parquet``.
    tables : list[str], optional
        Tables to validate. Defaults to all known tables that exist.

    Returns
    -------
    dict mapping table_name → list of ValidationIssue
    """
    if tables is None:
        tables = list(TABLE_SCHEMAS.keys())

    results: dict[str, list[ValidationIssue]] = {}

    for table_name in tables:
        pq_path = data_dir / f"{table_name}.parquet"
        if not pq_path.exists():
            results[table_name] = [
                ValidationIssue(table_name, Severity.WARNING,
                                f"File not found: {pq_path}")
            ]
            continue

        try:
            df = pd.read_parquet(pq_path)
        except Exception as e:
            results[table_name] = [
                ValidationIssue(table_name, Severity.ERROR,
                                f"Failed to read parquet: {e}")
            ]
            continue

        results[table_name] = validate_table(df, table_name)

    return results


def has_errors(issues: list[ValidationIssue]) -> bool:
    """Check if any issue is an ERROR."""
    return any(i.severity == Severity.ERROR for i in issues)
