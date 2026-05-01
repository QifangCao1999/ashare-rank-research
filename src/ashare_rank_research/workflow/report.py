"""Report generation — produce Markdown report.md for an experiment run."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def _fmt(v: Any, precision: int = 4) -> str:
    """Format a metric value for display."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{precision}f}"
    return str(v)


def generate_report_md(
    run_id: str,
    cfg: dict[str, Any],
    eval_results: dict[str, Any],
    data_source: str = "synthetic",
    mode: str = "smoke",
    notes: str = "",
) -> str:
    """Generate a Markdown experiment report.

    Parameters
    ----------
    run_id : Unique identifier for this experiment run.
    cfg : Resolved config dict.
    eval_results : Dict from workflow.evaluate.run_evaluation().

    Returns
    -------
    Markdown string.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    model_params = eval_results.get("model_params", {})
    model_name = model_params.get("model_name", "unknown")

    lines: list[str] = []
    lines.append(f"# Experiment Report: {run_id}\n")
    lines.append(f"**Date**: {now}  ")
    lines.append(f"**Model**: {model_name}  ")
    lines.append(f"**Data Source**: {data_source}  ")
    lines.append(f"**Mode**: {mode}  ")
    lines.append("")

    # Warnings
    lines.append("## ⚠️ Important Notes\n")
    if data_source in ("synthetic", "mock"):
        lines.append("- **Data is synthetic (mock).** Results have NO investment significance.")
    elif data_source == "tushare":
        lines.append("- **Data is real (Tushare).** Results are for research only.")
        lines.append("- Small-sample smoke results may not generalize to full market.")
    lines.append("- Conclusions should primarily be based on **test metrics**.")
    lines.append("- This is a research tool. NOT suitable for live trading.")
    lines.append("")

    # Config summary
    lines.append("## Configuration Summary\n")
    lines.append(f"- Start date: {cfg.get('start_date', 'N/A')}")
    lines.append(f"- End date: {cfg.get('end_date', 'N/A')}")
    labels_cfg = cfg.get("labels", {})
    lines.append(f"- Entry offset: T+{labels_cfg.get('entry_offset', 1)}")
    lines.append(f"- Exit offset: T+{labels_cfg.get('exit_offset', 5)}")
    lines.append(f"- Num quantiles: {labels_cfg.get('num_quantiles', 5)}")

    uni_cfg = cfg.get("universe", {})
    lines.append(f"- Universe exchanges: {uni_cfg.get('exchanges', [])}")
    lines.append(f"- Min listing days: {uni_cfg.get('min_listing_days', 120)}")
    lines.append(f"- ST filter config: enable_st_filter={uni_cfg.get('enable_st_filter', True)}")
    lines.append(f"- ST missing handling: {uni_cfg.get('if_missing_st_history', 'warn_and_disable')}")
    lines.append("")

    # ST / Risk Flags Status
    st_status = eval_results.get("st_filter_status")
    if st_status:
        lines.append("## ST / Risk Flags Status\n")
        lines.append(f"| Field | Value |")
        lines.append(f"|-------|-------|")
        lines.append(f"| risk_flags_source_present | {st_status.get('has_historical_data', 'unknown')} |")
        lines.append(f"| st_filter_active | {st_status.get('effectively_enabled', 'unknown')} |")
        lines.append(f"| st_filter_config | enable_st_filter={st_status.get('enable_st_filter', 'N/A')} |")
        lines.append(f"| if_missing_st_history | {st_status.get('if_missing_st_history', 'N/A')} |")
        risk_counts = st_status.get('risk_type_counts', {})
        if risk_counts:
            lines.append(f"| risk_type_counts | {risk_counts} |")
        else:
            lines.append(f"| risk_type_counts | (empty — no historical intervals) |")
        lines.append("")
        if not st_status.get('effectively_enabled', False):
            lines.append(
                "> ⚠️ **ST filter is NOT active.** "
                "This means stocks under ST/*ST may be included in the universe. "
                "An empty risk_flags table does NOT mean \"no stocks are ST\" — "
                "it means historical ST data is unavailable.\n"
            )
    lines.append("")

    # Model parameters
    lines.append("## Model Parameters\n")
    lines.append(f"```json\n{json.dumps(model_params, indent=2, default=str)}\n```\n")

    # Metrics for each split
    for split in ["train", "valid", "test"]:
        metrics = eval_results.get(f"{split}_metrics")
        if metrics is None:
            lines.append(f"## {split.capitalize()} Metrics\n")
            lines.append("*Not available.*\n")
            continue

        ic = metrics.get("ic", {})
        ndcg = metrics.get("ndcg", {})
        grp = metrics.get("group_returns", {})
        prec = metrics.get("precision_at_top", {})

        emphasis = " ⭐" if split == "test" else ""
        lines.append(f"## {split.capitalize()} Metrics{emphasis}\n")

        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| N predictions | {metrics.get('n_predictions', 'N/A')} |")
        lines.append(f"| IC mean | {_fmt(ic.get('ic_mean'))} |")
        lines.append(f"| IC std | {_fmt(ic.get('ic_std'))} |")
        lines.append(f"| ICIR | {_fmt(ic.get('icir'))} |")
        lines.append(f"| IC positive ratio | {_fmt(ic.get('ic_positive_ratio'))} |")
        lines.append(f"| IC valid days | {ic.get('n_days', 'N/A')} |")
        lines.append(f"| NDCG@{metrics.get('ndcg_k', 10)} mean | {_fmt(ndcg.get('ndcg_mean'))} |")
        lines.append(f"| Top quantile return | {_fmt(grp.get('top_quantile_return'))} |")
        lines.append(f"| Bottom quantile return | {_fmt(grp.get('bottom_quantile_return'))} |")
        lines.append(f"| Top-bottom spread | {_fmt(grp.get('top_bottom_spread'))} |")
        lines.append(f"| Precision@Top{int(prec.get('top_pct', 0.1) * 100)}% | {_fmt(prec.get('precision_at_top'))} |")
        lines.append("")

        # Per-year breakdown
        yearly = metrics.get("per_year", [])
        if yearly:
            lines.append(f"### {split.capitalize()} Per-Year Breakdown\n")
            lines.append("| Year | IC Mean | IC Std | Days | Top Q Ret | Bottom Q Ret | Spread |")
            lines.append("|------|---------|--------|------|-----------|--------------|--------|")
            for yr in yearly:
                lines.append(
                    f"| {yr['year']} "
                    f"| {_fmt(yr.get('ic_mean'))} "
                    f"| {_fmt(yr.get('ic_std'))} "
                    f"| {yr.get('n_days', 0)} "
                    f"| {_fmt(yr.get('top_quantile_return'))} "
                    f"| {_fmt(yr.get('bottom_quantile_return'))} "
                    f"| {_fmt(yr.get('top_bottom_spread'))} |"
                )
            lines.append("")

    # Feature importance
    fi = eval_results.get("feature_importance")
    if fi:
        lines.append("## Feature Importance (top 15)\n")
        lines.append("| Rank | Feature | Importance |")
        lines.append("|------|---------|------------|")
        for i, f in enumerate(fi[:15]):
            lines.append(f"| {i+1} | {f['feature']} | {_fmt(f['importance'])} |")
        lines.append("")

    # Group returns detail
    lines.append("## Group Returns (Test)\n")
    test_grp = eval_results.get("test_metrics", {})
    if test_grp:
        grp_ret = test_grp.get("group_returns", {}).get("group_returns", {})
        if grp_ret:
            lines.append("| Quantile | Avg Return |")
            lines.append("|----------|------------|")
            for q in sorted(grp_ret.keys()):
                lines.append(f"| Q{q} | {_fmt(grp_ret[q])} |")
            lines.append("")

    # Leakage risk
    lines.append("## Data Leakage Risk Assessment\n")
    lines.append("- [ ] No future information used in features (verified by test_no_future_leakage)")
    lines.append("- [ ] Train-only processor fit (verified by test_processors_train_only)")
    lines.append("- [ ] Time-based split, no random shuffle (verified by test_time_split)")
    lines.append("- [ ] LGBMRanker group-by-date correct (verified by test_lgbm_grouping)")
    lines.append("")

    # Conclusion
    lines.append("## Conclusion\n")
    if data_source in ("synthetic", "mock"):
        lines.append(f"- Data source: **{data_source}** — results are for engineering validation only.")
    else:
        lines.append(f"- Data source: **{data_source}** — small-sample research results.")
    lines.append(f"- Mode: **{mode}**")
    if notes:
        lines.append(f"- Notes: {notes}")
    lines.append("")
    lines.append("## Next Steps\n")
    lines.append("- [ ] Batch 4: Lightweight backtesting with execution rules")
    lines.append("- [ ] Run with real Tushare data for meaningful signal evaluation")
    lines.append("- [ ] Iterate with feature/model changes via iterate-once")
    lines.append("")

    return "\n".join(lines)
