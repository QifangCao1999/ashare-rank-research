"""Experiment orchestrator — wire together train, evaluate, record.

Generates a unique run_id, creates the run directory, saves all artifacts.
Supports single-hypothesis iteration via iterate_once().
"""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_rank_research.config import resolve_data_source
from ashare_rank_research.utils.io import ensure_dir, save_parquet
from ashare_rank_research.utils.logging import get_logger
from ashare_rank_research.workflow.evaluate import run_evaluation
from ashare_rank_research.workflow.report import generate_report_md
from ashare_rank_research.workflow.train import run_training

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Hypothesis templates for iterate-once
# ──────────────────────────────────────────────────────────────

HYPOTHESIS_POOL: list[dict[str, Any]] = [
    {
        "id": "increase_n_estimators",
        "hypothesis": "Increasing LGBMRanker n_estimators from 200 to 400 may improve ranking quality by allowing the model to learn more complex patterns.",
        "change_type": "model_param",
        "apply": lambda cfg: _set_nested(cfg, ["model", "lgbm_params", "n_estimators"], 400),
        "description": "model.lgbm_params.n_estimators: 200 → 400",
    },
    {
        "id": "reduce_learning_rate",
        "hypothesis": "Reducing learning_rate from 0.05 to 0.02 may reduce overfitting and improve test-set IC stability.",
        "change_type": "model_param",
        "apply": lambda cfg: _set_nested(cfg, ["model", "lgbm_params", "learning_rate"], 0.02),
        "description": "model.lgbm_params.learning_rate: 0.05 → 0.02",
    },
    {
        "id": "more_leaves",
        "hypothesis": "Increasing num_leaves from 31 to 63 allows the model to capture more complex cross-sectional interactions.",
        "change_type": "model_param",
        "apply": lambda cfg: _set_nested(cfg, ["model", "lgbm_params", "num_leaves"], 63),
        "description": "model.lgbm_params.num_leaves: 31 → 63",
    },
    {
        "id": "lower_subsample",
        "hypothesis": "Lowering subsample from 0.8 to 0.6 adds more regularization, potentially improving out-of-sample IC.",
        "change_type": "model_param",
        "apply": lambda cfg: _set_nested(cfg, ["model", "lgbm_params", "subsample"], 0.6),
        "description": "model.lgbm_params.subsample: 0.8 → 0.6",
    },
    {
        "id": "top_k_5",
        "hypothesis": "Using top_k=5 instead of 10 concentrates the portfolio on higher-conviction picks and may improve average holding return.",
        "change_type": "backtest_param",
        "apply": lambda cfg: _set_nested(cfg, ["backtest", "top_k"], 5),
        "description": "backtest.top_k: 10 → 5",
    },
]


def _set_nested(cfg: dict, keys: list[str], value: Any) -> None:
    """Set a deeply nested config value, creating intermediate dicts as needed."""
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _generate_run_id(model_name: str, mode: str) -> str:
    """Generate a unique run ID: {model}_{mode}_{timestamp}."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{model_name}_{mode}_{ts}"


def _build_environment_txt() -> str:
    """Generate environment.txt content."""
    lines = [
        f"Python: {sys.version}",
        f"OS: {platform.platform()}",
        f"Machine: {platform.machine()}",
    ]

    # Package versions
    for pkg in ["pandas", "numpy", "scipy", "scikit-learn", "lightgbm", "pyarrow", "pydantic", "typer"]:
        try:
            mod = __import__(pkg.replace("-", "_"))
            ver = getattr(mod, "__version__", "unknown")
            lines.append(f"{pkg}: {ver}")
        except ImportError:
            lines.append(f"{pkg}: NOT INSTALLED")

    # LightGBM availability
    try:
        import lightgbm
        lines.append(f"lightgbm_available: true ({lightgbm.__version__})")
    except ImportError:
        lines.append("lightgbm_available: false")

    # Tushare availability
    try:
        import tushare
        lines.append(f"tushare_available: true ({tushare.__version__})")
    except ImportError:
        lines.append("tushare_available: false")

    # Git hash
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            lines.append(f"git_commit: {result.stdout.strip()}")
        else:
            lines.append("git_commit: N/A")
    except Exception:
        lines.append("git_commit: N/A")

    return "\n".join(lines)


def _build_data_snapshot(cfg: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Build basic data_snapshot.json for this run."""
    data_source = resolve_data_source(cfg)
    snapshot: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "mode": cfg.get("mode", "smoke"),
        "start_date": cfg.get("start_date"),
        "end_date": cfg.get("end_date"),
        "is_synthetic": data_source != "tushare",
        "files": {},
    }

    # Scan key parquet files
    for name, rel_path in [
        ("train", "data/processed/dataset/train.parquet"),
        ("valid", "data/processed/dataset/valid.parquet"),
        ("test", "data/processed/dataset/test.parquet"),
        ("features", "data/features/features.parquet"),
        ("labels", "data/labels/ranking_labels.parquet"),
        ("universe", "data/processed/universe.parquet"),
    ]:
        fp = project_root / rel_path
        if fp.exists():
            df = pd.read_parquet(fp)
            snapshot["files"][name] = {
                "path": rel_path,
                "row_count": len(df),
                "column_count": len(df.columns),
            }
            if "trade_date" in df.columns:
                snapshot["files"][name]["min_trade_date"] = str(df["trade_date"].min())
                snapshot["files"][name]["max_trade_date"] = str(df["trade_date"].max())
            if "ts_code" in df.columns:
                snapshot["files"][name]["unique_ts_code_count"] = int(df["ts_code"].nunique())

    return snapshot


def _update_registry(
    registry_path: Path,
    run_id: str,
    cfg: dict[str, Any],
    eval_results: dict[str, Any],
) -> None:
    """Append a row to experiments/registry.csv."""
    ensure_dir(registry_path.parent)

    model_params = eval_results.get("model_params", {})
    test_metrics = eval_results.get("test_metrics") or {}
    test_ic = test_metrics.get("ic", {}) if test_metrics else {}
    test_grp = test_metrics.get("group_returns", {}) if test_metrics else {}
    test_ndcg = test_metrics.get("ndcg", {}) if test_metrics else {}

    data_source = resolve_data_source(cfg)
    row = {
        "run_id": run_id,
        "datetime": datetime.now(timezone.utc).isoformat(),
        "mode": cfg.get("mode", "smoke"),
        "data_source": data_source,
        "model_name": model_params.get("model_name", "unknown"),
        "feature_version": "v1",
        "label_version": "forward_return_1o_5c_q5",
        "train_range": f"{cfg.get('start_date', '')}",
        "valid_range": "",
        "test_range": "",
        "rank_ic_mean_test": test_ic.get("ic_mean", ""),
        "icir_test": test_ic.get("icir", ""),
        "top_bottom_spread_test": test_grp.get("top_bottom_spread", ""),
        "ndcg_test": test_ndcg.get("ndcg_mean", ""),
        "backtest_annual_return": "",
        "backtest_max_drawdown": "",
        "notes": f"{data_source} {cfg.get('mode', 'smoke')} | {model_params.get('model_name', '')}",
        "status": "smoke_only" if data_source == "synthetic" else "needs_review",
    }

    file_exists = registry_path.exists()
    with open(registry_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    logger.info(f"Registry updated: {registry_path}")


def run_experiment(
    cfg: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Run complete experiment: train → evaluate → record.

    Returns dict with run_id, run_dir, eval_results.
    """
    # 1. Train
    train_result = run_training(cfg, project_root)
    model_name = train_result["model_name"]
    mode = cfg.get("mode", "smoke")
    data_source = resolve_data_source(cfg)
    source_label = data_source  # "tushare" or "synthetic"

    # 2. Generate run ID and directory
    run_id = _generate_run_id(model_name, mode)
    run_dir = project_root / "experiments" / "runs" / run_id
    ensure_dir(run_dir)
    logger.info(f"Experiment run: {run_id} → {run_dir}")

    # 3. Evaluate
    eval_results = run_evaluation(train_result, cfg, project_root)

    # 3b. Resolve ST filter status for report
    try:
        from ashare_rank_research.config import resolve_data_dir
        from ashare_rank_research.universe.risk_flags import RiskFlagsProvider
        _data_dir = resolve_data_dir(cfg, project_root)
        _rf_path = _data_dir / "risk_flags.parquet"
        _rf_df = None
        if _rf_path.exists():
            _rf_df = pd.read_parquet(_rf_path)
            if len(_rf_df) == 0:
                _rf_df = None
        _uni_cfg = cfg.get("universe", {})
        _rfp = RiskFlagsProvider(risk_flags_df=_rf_df, config=_uni_cfg)
        eval_results["st_filter_status"] = _rfp.get_status_summary()
    except Exception as e:
        logger.debug(f"Could not resolve ST filter status for report: {e}")

    # 4. Save artifacts
    # Config
    import yaml
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

    # Data snapshot
    snapshot = _build_data_snapshot(cfg, project_root)
    snapshot["run_id"] = run_id
    with open(run_dir / "data_snapshot.json", "w") as f:
        json.dump(snapshot, f, indent=2, default=str)

    # Metrics
    metrics_out = {}
    for split in ["train", "valid", "test"]:
        m = eval_results.get(f"{split}_metrics")
        if m:
            # Strip daily details for summary metrics file
            summary = {k: v for k, v in m.items() if k != "ic_daily"}
            metrics_out[split] = summary
    metrics_out["model_params"] = eval_results.get("model_params", {})

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2, default=str)

    # Feature importance
    fi = eval_results.get("feature_importance")
    if fi:
        fi_df = pd.DataFrame(fi)
        fi_df.to_csv(run_dir / "feature_importance.csv", index=False)

    # Predictions
    for split_name, preds in train_result["predictions"].items():
        save_parquet(preds, run_dir / f"predictions_{split_name}.parquet", source_label=source_label)

    # Report
    report_md = generate_report_md(
        run_id=run_id,
        cfg=cfg,
        eval_results=eval_results,
        data_source=data_source,
        mode=mode,
    )
    with open(run_dir / "report.md", "w") as f:
        f.write(report_md)

    # Environment
    env_txt = _build_environment_txt()
    with open(run_dir / "environment.txt", "w") as f:
        f.write(env_txt)

    # Model artifact
    model = train_result["model"]
    if hasattr(model, "save_model"):
        try:
            model.save_model(str(run_dir / "model.txt"))
        except Exception as e:
            logger.warning(f"Could not save model artifact: {e}")

    # 5. Update registry
    registry_path = project_root / "experiments" / "registry.csv"
    _update_registry(registry_path, run_id, cfg, eval_results)

    logger.info(f"Experiment {run_id} complete. Artifacts in {run_dir}")

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "eval_results": eval_results,
        "model_name": model_name,
    }


# ──────────────────────────────────────────────────────────────
# iterate_once — single-hypothesis experiment iteration
# ──────────────────────────────────────────────────────────────

def _select_next_hypothesis(project_root: Path) -> dict[str, Any] | None:
    """Pick the next un-tested hypothesis from HYPOTHESIS_POOL.

    Looks at experiments/registry.csv notes column to detect already-tried IDs.
    """
    from ashare_rank_research.recorder.recorder import load_registry

    reg = load_registry(project_root)
    tried_ids: set[str] = set()
    if not reg.empty and "notes" in reg.columns:
        for note in reg["notes"].dropna():
            for hyp in HYPOTHESIS_POOL:
                if hyp["id"] in str(note):
                    tried_ids.add(hyp["id"])

    for hyp in HYPOTHESIS_POOL:
        if hyp["id"] not in tried_ids:
            return hyp
    return None


def _extract_key_metrics(eval_results: dict[str, Any]) -> dict[str, Any]:
    """Pull out flat test metrics for easy comparison."""
    test_m = eval_results.get("test_metrics") or {}
    ic = test_m.get("ic", {})
    grp = test_m.get("group_returns", {})
    ndcg = test_m.get("ndcg", {})
    prec = test_m.get("precision_at_top", {})
    return {
        "ic_mean": ic.get("ic_mean"),
        "icir": ic.get("icir"),
        "ic_positive_ratio": ic.get("ic_positive_ratio"),
        "ndcg_mean": ndcg.get("ndcg_mean"),
        "top_bottom_spread": grp.get("top_bottom_spread"),
        "top_q_return": grp.get("top_quantile_return"),
        "precision_at_top": prec.get("precision_at_top"),
    }


def _compare_metrics(
    before: dict[str, Any],
    after: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Compare before/after metrics.

    Returns (conclusion_hint, diff_dict).
    conclusion_hint: 'improved' | 'degraded' | 'mixed' | 'inconclusive'
    """
    diff: dict[str, Any] = {}
    improvements = 0
    degradations = 0
    # Higher is better for all these
    for key in ["ic_mean", "icir", "ndcg_mean", "top_bottom_spread", "top_q_return", "precision_at_top"]:
        b = before.get(key)
        a = after.get(key)
        if b is not None and a is not None:
            delta = a - b
            diff[key] = {"before": round(b, 6), "after": round(a, 6), "delta": round(delta, 6)}
            if delta > 1e-6:
                improvements += 1
            elif delta < -1e-6:
                degradations += 1

    if improvements > 0 and degradations == 0:
        hint = "improved"
    elif degradations > 0 and improvements == 0:
        hint = "degraded"
    elif improvements > 0 and degradations > 0:
        hint = "mixed"
    else:
        hint = "inconclusive"

    return hint, diff


def iterate_once(
    cfg: dict[str, Any],
    project_root: Path,
    hypothesis_id: str | None = None,
) -> dict[str, Any]:
    """Run a single-hypothesis experiment iteration.

    Steps:
      1. Read current best experiment from registry.
      2. Select next hypothesis (or use explicit hypothesis_id).
      3. Apply the config change.
      4. Run full pipeline: data → features → dataset → train → evaluate.
      5. Run backtest.
      6. Compare metrics before/after.
      7. Record results and update research log.

    Returns iteration result dict.
    """
    import copy
    import json

    from ashare_rank_research.recorder.recorder import get_best_run, load_registry
    from ashare_rank_research.recorder.research_log import append_iteration_entry
    from ashare_rank_research.workflow.backtest import run_backtest_workflow

    # ── 1. Read current best ─────────────────────────────────────
    best_run = get_best_run(project_root)
    if best_run is None:
        logger.warning("No prior experiment found — running baseline first.")
        metrics_before = {}
    else:
        logger.info(f"Current best run: {best_run.get('run_id')} (IC mean={best_run.get('rank_ic_mean_test')})")
        # Load full metrics from the run directory
        best_run_dir = project_root / "experiments" / "runs" / str(best_run["run_id"])
        metrics_json = best_run_dir / "metrics.json"
        if metrics_json.exists():
            with open(metrics_json) as f:
                prev_metrics = json.load(f)
            metrics_before = _extract_key_metrics({
                "test_metrics": prev_metrics.get("test"),
            })
        else:
            metrics_before = {
                "ic_mean": float(best_run.get("rank_ic_mean_test", 0) or 0),
                "icir": float(best_run.get("icir_test", 0) or 0),
                "top_bottom_spread": float(best_run.get("top_bottom_spread_test", 0) or 0),
                "ndcg_mean": float(best_run.get("ndcg_test", 0) or 0),
            }

    # ── 2. Select hypothesis ─────────────────────────────────────
    if hypothesis_id:
        hypothesis = None
        for h in HYPOTHESIS_POOL:
            if h["id"] == hypothesis_id:
                hypothesis = h
                break
        if hypothesis is None:
            raise ValueError(f"Unknown hypothesis_id: {hypothesis_id}. "
                             f"Available: {[h['id'] for h in HYPOTHESIS_POOL]}")
    else:
        hypothesis = _select_next_hypothesis(project_root)
        if hypothesis is None:
            raise RuntimeError(
                "All hypotheses in the pool have been tested. "
                "Add new hypotheses to HYPOTHESIS_POOL or specify --hypothesis."
            )

    logger.info(f"Hypothesis: [{hypothesis['id']}] {hypothesis['hypothesis']}")
    logger.info(f"Change: {hypothesis['description']}")

    # ── 3. Apply config change ───────────────────────────────────
    iter_cfg = copy.deepcopy(cfg)
    hypothesis["apply"](iter_cfg)

    # ── 4. Run experiment (train + evaluate) ─────────────────────
    exp_result = run_experiment(iter_cfg, project_root)
    run_id = exp_result["run_id"]
    eval_results = exp_result["eval_results"]
    metrics_after = _extract_key_metrics(eval_results)

    # ── 5. Run backtest ──────────────────────────────────────────
    bt_result = run_backtest_workflow(iter_cfg, project_root, run_id=run_id)
    bt_summary = bt_result["summary"]

    # Save backtest artifacts
    run_dir = project_root / "experiments" / "runs" / run_id
    from ashare_rank_research.utils.io import save_parquet as _save_pq
    if run_dir.exists():
        ec = bt_result.get("equity_curve")
        if ec is not None and not ec.empty:
            _save_pq(ec, run_dir / "backtest_equity_curve.parquet", source_label="synthetic")
        plog = bt_result.get("position_log")
        if plog is not None and not plog.empty:
            _save_pq(plog, run_dir / "backtest_position_log.parquet", source_label="synthetic")
        with open(run_dir / "backtest_summary.json", "w") as f:
            json.dump(bt_summary, f, indent=2, default=str)

    # Update registry backtest columns
    _update_registry_backtest_cols(project_root, run_id, bt_summary)

    # ── 6. Compare ───────────────────────────────────────────────
    conclusion_hint, diff = _compare_metrics(metrics_before, metrics_after)

    # Determine status
    data_source = "synthetic" if iter_cfg.get("mode") == "smoke" else "tushare"
    if data_source == "synthetic":
        status = "smoke_only"
    elif conclusion_hint == "improved":
        status = "needs_review"  # Must be reviewed — could be mock artifact
    elif conclusion_hint == "degraded":
        status = "rejected"
    else:
        status = "needs_review"

    # ── 7. Build iteration record ────────────────────────────────
    iteration_record = {
        "run_id": run_id,
        "hypothesis_id": hypothesis["id"],
        "hypothesis": hypothesis["hypothesis"],
        "implementation": hypothesis["description"],
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "diff": diff,
        "backtest_summary": {
            "cumulative_return": bt_summary.get("cumulative_return"),
            "annual_return": bt_summary.get("annual_return"),
            "max_drawdown": bt_summary.get("max_drawdown"),
            "win_rate": bt_summary.get("win_rate"),
        },
        "conclusion_hint": conclusion_hint,
        "status": status,
        "leakage_risk": "Low — same feature set, same time split, same pipeline.",
        "next_action": _suggest_next_action(conclusion_hint, hypothesis),
        "data_source": data_source,
    }

    # Save iteration record
    with open(run_dir / "iteration_record.json", "w") as f:
        json.dump(iteration_record, f, indent=2, default=str)

    # ── 8. Update registry notes & status ────────────────────────
    _update_registry_iteration(project_root, run_id, hypothesis, status)

    # ── 9. Append to research log ────────────────────────────────
    append_iteration_entry(
        project_root=project_root,
        iteration_record=iteration_record,
    )

    # ── 10. Update experiment_register.md ────────────────────────
    _update_experiment_register(project_root, iteration_record, eval_results)

    logger.info(f"Iteration complete: {run_id} — {conclusion_hint} ({status})")
    return iteration_record


def _suggest_next_action(hint: str, hypothesis: dict) -> str:
    """Suggest the next action based on comparison outcome."""
    if hint == "improved":
        return ("Metrics improved. Review if improvement is meaningful or artifact of synthetic data. "
                "Consider testing the next hypothesis from the pool.")
    elif hint == "degraded":
        return (f"Metrics degraded with '{hypothesis['id']}'. Revert this change. "
                f"Try the next hypothesis from the pool.")
    elif hint == "mixed":
        return (f"Mixed results with '{hypothesis['id']}'. Some metrics improved, some degraded. "
                f"Mark as needs_review and try the next hypothesis.")
    else:
        return "Inconclusive. Try the next hypothesis or run with more data."


def _update_registry_iteration(
    project_root: Path,
    run_id: str,
    hypothesis: dict,
    status: str,
) -> None:
    """Update registry.csv notes and status for the iteration run."""
    import csv

    reg_path = project_root / "experiments" / "registry.csv"
    if not reg_path.exists():
        return

    rows = []
    with open(reg_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for row in reader:
            if row.get("run_id") == run_id:
                row["notes"] = f"iterate-once | {hypothesis['id']} | {hypothesis['description']}"
                row["status"] = status
            rows.append(row)

    if rows and fieldnames:
        with open(reg_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _update_registry_backtest_cols(
    project_root: Path,
    run_id: str,
    summary: dict,
) -> None:
    """Update registry.csv backtest columns."""
    import csv

    reg_path = project_root / "experiments" / "registry.csv"
    if not reg_path.exists():
        return

    rows = []
    with open(reg_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for row in reader:
            if row.get("run_id") == run_id:
                row["backtest_annual_return"] = str(round(summary.get("annual_return", 0), 6))
                row["backtest_max_drawdown"] = str(round(summary.get("max_drawdown", 0), 6))
            rows.append(row)

    if rows and fieldnames:
        with open(reg_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _update_experiment_register(
    project_root: Path,
    iteration_record: dict[str, Any],
    eval_results: dict[str, Any],
) -> None:
    """Append iteration entry to docs/experiment_register.md."""
    reg_path = project_root / "docs" / "experiment_register.md"
    run_id = iteration_record["run_id"]
    hyp_id = iteration_record["hypothesis_id"]
    status = iteration_record["status"]
    hint = iteration_record["conclusion_hint"]
    diff = iteration_record.get("diff", {})

    lines = [
        f"\n---\n",
        f"## Experiment: {run_id}\n",
        f"\n",
        f"- **Hypothesis**: `{hyp_id}` — {iteration_record['hypothesis']}\n",
        f"- **Implementation**: {iteration_record['implementation']}\n",
        f"- **Status**: {status}\n",
        f"- **Outcome**: {hint}\n",
        f"- **Data Source**: {iteration_record.get('data_source', 'synthetic')}\n",
        f"\n",
        f"### Metrics Comparison (Test)\n",
        f"\n",
        f"| Metric | Before | After | Delta |\n",
        f"|--------|--------|-------|-------|\n",
    ]

    for key, d in diff.items():
        lines.append(
            f"| {key} | {d['before']:.4f} | {d['after']:.4f} | {d['delta']:+.4f} |\n"
        )

    bt = iteration_record.get("backtest_summary", {})
    if bt:
        lines.append(f"\n### Backtest Summary\n\n")
        lines.append(f"| Metric | Value |\n")
        lines.append(f"|--------|-------|\n")
        for k, v in bt.items():
            if v is not None:
                lines.append(f"| {k} | {v:.4f} |\n")

    lines.append(f"\n### Notes\n\n")
    lines.append(f"- Leakage risk: {iteration_record.get('leakage_risk', 'N/A')}\n")
    lines.append(f"- Next action: {iteration_record.get('next_action', 'N/A')}\n")

    with open(reg_path, "a") as f:
        f.writelines(lines)
