"""Data catalog — registry of data tables, their paths, and metadata.

Provides a single point of truth for locating raw, interim, and processed
data files, plus metadata about their origin and freshness.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TableEntry:
    """Metadata for one data table."""

    name: str
    path: str
    data_source: str  # "synthetic" | "tushare" | "mixed" | "fallback"
    row_count: int = 0
    column_count: int = 0
    min_trade_date: str | None = None
    max_trade_date: str | None = None
    unique_ts_code_count: int | None = None
    updated_at: str | None = None


class DataCatalog:
    """Maintains a registry of data tables in a project.

    Usage::

        catalog = DataCatalog(data_dir=Path("data/raw/mock"))
        catalog.register("daily", "daily.parquet", data_source="synthetic")
        catalog.save()
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self._entries: dict[str, TableEntry] = {}
        self._catalog_path = self.data_dir / "catalog.json"

    def register(
        self,
        table_name: str,
        filename: str,
        data_source: str = "synthetic",
    ) -> TableEntry:
        """Register or update a table entry by reading the parquet file."""
        pq_path = self.data_dir / filename
        if not pq_path.exists():
            raise FileNotFoundError(f"Cannot register: {pq_path} not found.")

        df = pd.read_parquet(pq_path)
        entry = TableEntry(
            name=table_name,
            path=str(pq_path),
            data_source=data_source,
            row_count=len(df),
            column_count=len(df.columns),
            updated_at=datetime.now().isoformat(),
        )

        # Extract date / ts_code stats if columns exist
        if "trade_date" in df.columns:
            dates = df["trade_date"].dropna().astype(str)
            if len(dates) > 0:
                entry.min_trade_date = dates.min()
                entry.max_trade_date = dates.max()
        elif "cal_date" in df.columns:
            dates = df["cal_date"].dropna().astype(str)
            if len(dates) > 0:
                entry.min_trade_date = dates.min()
                entry.max_trade_date = dates.max()

        if "ts_code" in df.columns:
            entry.unique_ts_code_count = int(df["ts_code"].nunique())

        self._entries[table_name] = entry
        logger.info(f"Catalog registered: {table_name} ({entry.row_count} rows, source={data_source})")
        return entry

    def get(self, table_name: str) -> TableEntry | None:
        """Retrieve a registered table entry, or None."""
        return self._entries.get(table_name)

    def list_tables(self) -> list[str]:
        """Return names of all registered tables."""
        return sorted(self._entries.keys())

    def to_dict(self) -> dict[str, Any]:
        """Serialize the catalog to a JSON-safe dict."""
        return {
            "data_dir": str(self.data_dir),
            "tables": {name: asdict(entry) for name, entry in self._entries.items()},
            "generated_at": datetime.now().isoformat(),
        }

    def save(self) -> Path:
        """Save catalog to catalog.json in the data directory."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with open(self._catalog_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Catalog saved: {self._catalog_path}")
        return self._catalog_path

    @classmethod
    def load(cls, data_dir: Path) -> "DataCatalog":
        """Load an existing catalog from disk."""
        catalog = cls(data_dir)
        cat_path = data_dir / "catalog.json"
        if cat_path.exists():
            with open(cat_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for name, entry_dict in raw.get("tables", {}).items():
                catalog._entries[name] = TableEntry(**entry_dict)
            logger.info(f"Catalog loaded: {len(catalog._entries)} tables from {cat_path}")
        return catalog
