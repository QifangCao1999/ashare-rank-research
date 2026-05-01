"""Recorder — manages experiment registry and artifacts.

Wraps the experiment workflow output and provides helpers for
querying past runs and comparing experiments.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def load_registry(project_root: Path) -> pd.DataFrame:
    """Load experiments/registry.csv as a DataFrame."""
    registry_path = project_root / "experiments" / "registry.csv"
    if not registry_path.exists():
        logger.warning("No registry.csv found.")
        return pd.DataFrame()
    return pd.read_csv(registry_path)


def get_best_run(
    project_root: Path,
    metric: str = "rank_ic_mean_test",
    higher_is_better: bool = True,
) -> dict[str, Any] | None:
    """Find the best run by a given metric."""
    reg = load_registry(project_root)
    if reg.empty or metric not in reg.columns:
        return None

    reg[metric] = pd.to_numeric(reg[metric], errors="coerce")
    valid = reg.dropna(subset=[metric])
    if valid.empty:
        return None

    if higher_is_better:
        best = valid.loc[valid[metric].idxmax()]
    else:
        best = valid.loc[valid[metric].idxmin()]

    return best.to_dict()


def list_runs(project_root: Path, limit: int = 10) -> list[dict[str, Any]]:
    """List recent experiment runs."""
    reg = load_registry(project_root)
    if reg.empty:
        return []
    recent = reg.tail(limit)
    return recent.to_dict(orient="records")


def get_run_report(project_root: Path, run_id: str) -> str | None:
    """Read the report.md for a specific run, or None if not found."""
    report_path = project_root / "experiments" / "runs" / run_id / "report.md"
    if report_path.exists():
        return report_path.read_text(encoding="utf-8")
    return None


def count_runs(project_root: Path) -> int:
    """Return total number of experiment runs."""
    reg = load_registry(project_root)
    return len(reg)
