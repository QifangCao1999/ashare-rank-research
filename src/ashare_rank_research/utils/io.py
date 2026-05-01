"""I/O utilities: parquet read/write, directory creation."""

from pathlib import Path

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def ensure_dir(path: Path | str) -> Path:
    """Create directory (and parents) if it doesn't exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_parquet(df: pd.DataFrame, path: Path | str, *, source_label: str = "unknown") -> Path:
    """Save DataFrame to parquet, ensuring parent dirs exist."""
    p = Path(path)
    ensure_dir(p.parent)
    df.to_parquet(p, index=False, engine="pyarrow")
    logger.info(f"Saved {len(df)} rows to {p} [source={source_label}]")
    return p


def load_parquet(path: Path | str) -> pd.DataFrame:
    """Load a parquet file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p}")
    df = pd.read_parquet(p, engine="pyarrow")
    logger.info(f"Loaded {len(df)} rows from {p}")
    return df
