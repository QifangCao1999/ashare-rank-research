"""Research log updater — appends experiment entries to docs/research_log.md."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def append_experiment_entry(
    project_root: Path,
    run_id: str,
    model_name: str,
    mode: str,
    data_source: str,
    eval_results: dict[str, Any],
) -> None:
    """Append an experiment entry to docs/research_log.md."""
    log_path = project_root / "docs" / "research_log.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    test_metrics = eval_results.get("test_metrics") or {}
    test_ic = test_metrics.get("ic", {}) if test_metrics else {}
    test_grp = test_metrics.get("group_returns", {}) if test_metrics else {}
    test_ndcg = test_metrics.get("ndcg", {}) if test_metrics else {}
    test_prec = test_metrics.get("precision_at_top", {}) if test_metrics else {}

    entry = f"""
---

## Entry: {run_id}

**Date**: {now}
**Model**: {model_name}
**Status**: completed
**Data Source**: {data_source}
**Mode**: {mode}

### Test Metrics (primary)

| Metric | Value |
|--------|-------|
| IC mean | {_fmt(test_ic.get('ic_mean'))} |
| ICIR | {_fmt(test_ic.get('icir'))} |
| IC positive ratio | {_fmt(test_ic.get('ic_positive_ratio'))} |
| NDCG mean | {_fmt(test_ndcg.get('ndcg_mean'))} |
| Top-bottom spread | {_fmt(test_grp.get('top_bottom_spread'))} |
| Top Q return | {_fmt(test_grp.get('top_quantile_return'))} |
| Precision@Top10% | {_fmt(test_prec.get('precision_at_top'))} |

### Notes

- Run directory: `experiments/runs/{run_id}/`
- Full report: `experiments/runs/{run_id}/report.md`
- Data source: **{data_source}** — results have NO investment significance.

### Next Steps

→ Batch 4: Lightweight backtesting with execution rules.
"""

    with open(log_path, "a") as f:
        f.write(entry)

    logger.info(f"Research log updated: {log_path}")


def append_iteration_entry(
    project_root: Path,
    iteration_record: dict[str, Any],
) -> None:
    """Append a single-hypothesis iteration entry to docs/research_log.md."""
    log_path = project_root / "docs" / "research_log.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    run_id = iteration_record["run_id"]
    hyp_id = iteration_record["hypothesis_id"]
    hypothesis = iteration_record["hypothesis"]
    implementation = iteration_record["implementation"]
    metrics_before = iteration_record.get("metrics_before", {})
    metrics_after = iteration_record.get("metrics_after", {})
    diff = iteration_record.get("diff", {})
    bt = iteration_record.get("backtest_summary", {})
    conclusion_hint = iteration_record["conclusion_hint"]
    status = iteration_record["status"]
    leakage_risk = iteration_record.get("leakage_risk", "N/A")
    next_action = iteration_record.get("next_action", "N/A")
    data_source = iteration_record.get("data_source", "synthetic")

    entry_lines = [
        f"\n---\n\n",
        f"## Iteration: {run_id}\n\n",
        f"**Date**: {now}\n",
        f"**Hypothesis**: `{hyp_id}` — {hypothesis}\n",
        f"**Implementation**: {implementation}\n",
        f"**Status**: {status}\n",
        f"**Outcome**: {conclusion_hint}\n",
        f"**Data Source**: {data_source}\n\n",
        f"### Metrics Comparison (Test)\n\n",
        f"| Metric | Before | After | Delta |\n",
        f"|--------|--------|-------|-------|\n",
    ]

    for key, d in diff.items():
        entry_lines.append(
            f"| {key} | {_fmt(d.get('before'))} | {_fmt(d.get('after'))} | {d.get('delta', 0):+.4f} |\n"
        )

    if not diff:
        entry_lines.append("| (no prior metrics to compare) | — | — | — |\n")

    if bt:
        entry_lines.append(f"\n### Backtest Summary\n\n")
        entry_lines.append(f"| Metric | Value |\n")
        entry_lines.append(f"|--------|-------|\n")
        for k, v in bt.items():
            if v is not None:
                entry_lines.append(f"| {k} | {_fmt(v)} |\n")

    entry_lines.append(f"\n### Leakage Risk Assessment\n\n")
    entry_lines.append(f"{leakage_risk}\n\n")

    entry_lines.append(f"### Next Action\n\n")
    entry_lines.append(f"{next_action}\n\n")

    entry_lines.append(f"### Notes\n\n")
    entry_lines.append(f"- Run directory: `experiments/runs/{run_id}/`\n")
    entry_lines.append(f"- Data source: **{data_source}** — results have NO investment significance.\n")

    with open(log_path, "a") as f:
        f.writelines(entry_lines)

    logger.info(f"Research log iteration entry appended: {log_path}")
