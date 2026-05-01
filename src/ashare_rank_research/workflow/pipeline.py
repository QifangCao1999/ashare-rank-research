"""Full pipeline orchestrator — chain all stages from data to backtest.

Stages (in order):
  1. Data acquisition (mock generation OR skip if real data already exists)
  2. validate-data
  3. build-universe
  4. build-labels
  5. build-features
  6. build-dataset
  7. train (→ experiment: train + evaluate + record)
  8. backtest

Data source is determined by config `data_source.provider`:
  - 'tushare' → use data/raw/tushare/
  - 'mock' / anything else → use data/raw/mock/ (generate synthetic)

⚠️ Default mode is ALWAYS smoke. Full mode requires explicit request.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ashare_rank_research.config import resolve_data_dir, resolve_data_source
from ashare_rank_research.utils.logging import get_logger

logger = get_logger(__name__)


def run_pipeline(
    cfg: dict[str, Any],
    project_root: Path,
    *,
    skip_data: bool = False,
) -> dict[str, Any]:
    """Execute the full pipeline end-to-end.

    Parameters
    ----------
    cfg : Resolved config dict.
    project_root : Project root path.
    skip_data : If True, skip Stage 1 (data acquisition). Assumes data already exists.

    Returns dict with experiment run_id and backtest summary.
    """
    from ashare_rank_research.data.calendar import TradingCalendar
    from ashare_rank_research.data.validators import Severity, validate_all_tables
    from ashare_rank_research.dataset.builder import build_dataset
    from ashare_rank_research.features.base import FeatureMeta
    from ashare_rank_research.features.pipeline import run_feature_pipeline, save_feature_metadata
    from ashare_rank_research.labels.forward_return import compute_forward_returns
    from ashare_rank_research.labels.ranking import build_ranking_labels
    from ashare_rank_research.universe.builder import UniverseBuilder
    from ashare_rank_research.universe.risk_flags import RiskFlagsProvider
    from ashare_rank_research.utils.io import load_parquet, save_parquet
    from ashare_rank_research.workflow.backtest import run_backtest_workflow
    from ashare_rank_research.workflow.experiment import run_experiment

    import json

    mode = cfg.get("mode", "smoke")
    data_source = resolve_data_source(cfg)
    data_dir = resolve_data_dir(cfg, project_root)
    source_label = data_source  # "tushare" or "synthetic"

    labels_dir = project_root / cfg.get("data_paths", {}).get("labels", "data/labels")
    labels_cfg = cfg.get("labels", {})
    start = cfg["start_date"].replace("-", "")
    end = cfg["end_date"].replace("-", "")

    logger.info(f"Pipeline: mode={mode}, data_source={data_source}, data_dir={data_dir}")

    # ── Stage 1: Data acquisition ────────────────────────────────
    if not skip_data:
        if data_source == "tushare":
            logger.info("Stage 1/8: Real data — checking if parquet files exist...")
            required = ["trade_cal.parquet", "stock_basic.parquet", "daily.parquet",
                        "adj_factor.parquet", "daily_basic.parquet"]
            missing = [f for f in required if not (data_dir / f).exists()]
            if missing:
                raise FileNotFoundError(
                    f"Real data missing in {data_dir}: {missing}. "
                    f"Run 'download-data --config <your_config>' first."
                )
            logger.info("Stage 1/8: Real data parquet files found.")
        else:
            logger.info("Stage 1/8: Generating mock data...")
            from ashare_rank_research.data.mock_generator import generate_mock_data
            mock_cfg = cfg.get("mock", {})
            generate_mock_data(
                output_dir=data_dir,
                start_date=start,
                end_date=end,
                seed=mock_cfg.get("random_seed", 42),
            )
            logger.info("Mock data generated.")
    else:
        logger.info("Stage 1/8: Skipping data acquisition (skip_data=True).")

    # ── Stage 2: Validate data ───────────────────────────────────
    logger.info("Stage 2/8: Validating data...")
    results = validate_all_tables(data_dir)
    for table_name, issues in results.items():
        errors = [i for i in issues if i.severity == Severity.ERROR]
        if errors:
            raise RuntimeError(f"Validation failed for {table_name}: {errors[0].message}")
    logger.info("Data validation passed.")

    # ── Stage 3: Build universe ──────────────────────────────────
    logger.info("Stage 3/8: Building universe...")
    trade_cal = load_parquet(data_dir / "trade_cal.parquet")
    stock_basic = load_parquet(data_dir / "stock_basic.parquet")
    daily = load_parquet(data_dir / "daily.parquet")

    risk_flags_path = data_dir / "risk_flags.parquet"
    risk_flags_df = None
    if risk_flags_path.exists():
        risk_flags_df = load_parquet(risk_flags_path)
        if len(risk_flags_df) == 0:
            risk_flags_df = None

    uni_cfg = cfg.get("universe", {})
    calendar = TradingCalendar(trade_cal)
    risk_provider = RiskFlagsProvider(risk_flags_df=risk_flags_df, config=uni_cfg)
    builder = UniverseBuilder(
        stock_basic=stock_basic,
        calendar=calendar,
        daily=daily,
        risk_flags_provider=risk_provider,
        config=uni_cfg,
    )
    universe = builder.build_universe_for_range(start, end)
    save_parquet(universe, project_root / "data" / "processed" / "universe.parquet",
                 source_label=source_label)
    logger.info(f"Universe: {len(universe)} entries, {universe['ts_code'].nunique()} stocks.")

    # ── Stage 4: Build labels ────────────────────────────────────
    logger.info("Stage 4/8: Building labels...")
    adj_factor = load_parquet(data_dir / "adj_factor.parquet")
    fwd = compute_forward_returns(
        daily=daily,
        adj_factor=adj_factor,
        calendar=calendar,
        entry_offset=labels_cfg.get("entry_offset", 1),
        exit_offset=labels_cfg.get("exit_offset", 5),
    )
    save_parquet(fwd, labels_dir / "forward_returns.parquet", source_label=source_label)
    ranked = build_ranking_labels(
        fwd,
        num_quantiles=labels_cfg.get("num_quantiles", 5),
        min_samples_per_day=labels_cfg.get("min_samples_per_day", 5),
    )
    save_parquet(ranked, labels_dir / "ranking_labels.parquet", source_label=source_label)
    logger.info(f"Labels: {len(fwd)} fwd returns, {len(ranked)} ranked.")

    # ── Stage 5: Build features ──────────────────────────────────
    logger.info("Stage 5/8: Building features...")
    daily_basic = None
    db_path = data_dir / "daily_basic.parquet"
    if db_path.exists():
        daily_basic = load_parquet(db_path)

    stock_basic_feat = None
    if cfg.get("features", {}).get("include_industry", False):
        stock_basic_feat = stock_basic

    features, metadata = run_feature_pipeline(
        daily=daily,
        adj_factor=adj_factor,
        daily_basic=daily_basic,
        stock_basic=stock_basic_feat,
    )
    feat_dir = project_root / "data" / "features"
    save_parquet(features, feat_dir / "features.parquet", source_label=source_label)
    save_feature_metadata(metadata, feat_dir)
    logger.info(f"Features: {len(metadata)} features built.")

    # ── Stage 6: Build dataset ───────────────────────────────────
    logger.info("Stage 6/8: Building dataset...")
    meta_path = feat_dir / "feature_metadata.json"
    with open(meta_path, "r") as f:
        meta_raw = json.load(f)
    feature_metadata = [FeatureMeta(**m) for m in meta_raw]

    time_cfg = cfg.get("time_split", {})
    proc_cfg = cfg.get("processor", None)

    split, processor, feat_cols = build_dataset(
        universe=universe,
        features=features,
        labels=ranked,
        feature_metadata=feature_metadata,
        time_split_cfg=time_cfg,
        processor_cfg=proc_cfg,
    )
    ds_dir = project_root / "data" / "processed" / "dataset"
    save_parquet(split.train, ds_dir / "train.parquet", source_label=source_label)
    save_parquet(split.valid, ds_dir / "valid.parquet", source_label=source_label)
    save_parquet(split.test, ds_dir / "test.parquet", source_label=source_label)
    if processor:
        processor.save(ds_dir / "processor_state.joblib")
    logger.info(f"Dataset: train={len(split.train)}, valid={len(split.valid)}, test={len(split.test)}")

    # ── Stage 7: Train + Evaluate (experiment) ───────────────────
    logger.info("Stage 7/8: Training and evaluating...")
    exp_result = run_experiment(cfg, project_root)
    run_id = exp_result["run_id"]
    logger.info(f"Experiment complete: {run_id}")

    # ── Stage 8: Backtest ────────────────────────────────────────
    logger.info("Stage 8/8: Running backtest...")
    bt_result = run_backtest_workflow(cfg, project_root, run_id=run_id)
    bt_summary = bt_result["summary"]

    # Save backtest artifacts
    run_dir = project_root / "experiments" / "runs" / run_id
    if run_dir.exists():
        ec = bt_result["equity_curve"]
        if not ec.empty:
            save_parquet(ec, run_dir / "backtest_equity_curve.parquet", source_label=source_label)
        plog = bt_result["position_log"]
        if not plog.empty:
            save_parquet(plog, run_dir / "backtest_position_log.parquet", source_label=source_label)
        with open(run_dir / "backtest_summary.json", "w") as f:
            json.dump(bt_summary, f, indent=2, default=str)

    # Update registry with backtest
    _update_registry_backtest(project_root, run_id, bt_summary)

    logger.info(f"Pipeline complete. data_source={data_source}")
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "eval_results": exp_result["eval_results"],
        "backtest_summary": bt_summary,
        "data_source": data_source,
    }


def _update_registry_backtest(project_root: Path, run_id: str, summary: dict) -> None:
    """Update registry.csv backtest columns for the given run."""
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
