"""CLI entry point for ashare_rank_research.

Batch 1A commands:
  - init              Create project directory structure
  - generate-mock-data  Generate synthetic mock data
  - build-labels      Build forward-return and ranking labels

Batch 1B commands:
  - validate-data     Validate data schema and integrity
  - build-universe    Build as-of stock universe

Batch 2 commands:
  - build-features    Compute price/volume features
  - build-dataset     Build train/valid/test dataset

Batch 3 commands:
  - train             Train ranking model (LGBMRanker / baseline / fallback)
  - evaluate          Evaluate model on all splits
  - make-report       Generate experiment report from last run

Batch 4 commands:
  - backtest          Run lightweight research backtest

Batch 5 commands:
  - run-pipeline      Execute full smoke pipeline end-to-end
  - iterate-once      Single-hypothesis experiment iteration

Real-data commands:
  - download-data     Download real Tushare data (requires TUSHARE_TOKEN)

All commands default to smoke mode. Full mode requires explicit --mode full.
CLI MUST NOT print Tushare tokens.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="ashare_rank_research",
    help="A-Share Daily Cross-Sectional Ranking Research CLI",
    no_args_is_help=True,
)
console = Console()


def _resolve_project_root() -> Path:
    """Find the project root (where pyproject.toml lives)."""
    cur = Path.cwd()
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return cur


@app.command()
def init():
    """Create project directory structure."""
    root = _resolve_project_root()
    dirs = [
        "data/raw/tushare",
        "data/raw/mock",
        "data/interim",
        "data/processed",
        "data/features",
        "data/labels",
        "data/snapshots",
        "artifacts/models",
        "artifacts/reports",
        "artifacts/figures",
        "artifacts/metrics",
        "experiments/runs",
        "notebooks",
    ]
    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True)
    console.print("[green]✓[/green] Project directories initialized.")


@app.command("generate-mock-data")
def generate_mock_data(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Generate synthetic mock data for smoke testing."""
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.data.mock_generator import generate_mock_data as _gen

    root = _resolve_project_root()
    cli_overrides = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    if cfg.get("mode") == "full":
        console.print("[red]ERROR[/red]: generate-mock-data is only for smoke mode.")
        raise typer.Exit(1)

    mock_cfg = cfg.get("mock", {})
    start = cfg["start_date"].replace("-", "")
    end = cfg["end_date"].replace("-", "")
    output_dir = root / cfg.get("data_paths", {}).get("raw_mock", "data/raw/mock")

    paths = _gen(
        output_dir=output_dir,
        start_date=start,
        end_date=end,
        seed=mock_cfg.get("random_seed", 42),
    )
    console.print(f"[green]✓[/green] Mock data generated: {len(paths)} tables in {output_dir}")
    console.print("  ⚠️  data_source=synthetic — NOT real market data")


@app.command("build-labels")
def build_labels(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Build forward-return and ranking labels from mock/real data."""
    import pandas as pd

    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.data.calendar import TradingCalendar
    from ashare_rank_research.labels.forward_return import compute_forward_returns
    from ashare_rank_research.labels.ranking import build_ranking_labels
    from ashare_rank_research.utils.io import load_parquet, save_parquet

    root = _resolve_project_root()
    cli_overrides = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    from ashare_rank_research.config import resolve_data_dir
    data_dir = resolve_data_dir(cfg, root)
    labels_dir = root / cfg.get("data_paths", {}).get("labels", "data/labels")
    labels_cfg = cfg.get("labels", {})

    # Load data
    trade_cal = load_parquet(data_dir / "trade_cal.parquet")
    daily = load_parquet(data_dir / "daily.parquet")
    adj_factor = load_parquet(data_dir / "adj_factor.parquet")

    # Build calendar
    calendar = TradingCalendar(trade_cal)

    # Compute forward returns
    fwd = compute_forward_returns(
        daily=daily,
        adj_factor=adj_factor,
        calendar=calendar,
        entry_offset=labels_cfg.get("entry_offset", 1),
        exit_offset=labels_cfg.get("exit_offset", 5),
    )
    save_parquet(fwd, labels_dir / "forward_returns.parquet", source_label="synthetic")

    # Build ranking labels
    ranked = build_ranking_labels(
        fwd,
        num_quantiles=labels_cfg.get("num_quantiles", 5),
        min_samples_per_day=labels_cfg.get("min_samples_per_day", 5),
    )
    save_parquet(ranked, labels_dir / "ranking_labels.parquet", source_label="synthetic")

    console.print(f"[green]✓[/green] Labels built: {len(fwd)} forward returns, {len(ranked)} ranked samples")
    console.print(f"  Output: {labels_dir}")
    console.print("  ⚠️  data_source=synthetic — NOT suitable for investment decisions")


@app.command("validate-data")
def validate_data(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Validate data files against expected schemas."""
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.data.validators import Severity, validate_all_tables

    root = _resolve_project_root()
    cli_overrides = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    from ashare_rank_research.config import resolve_data_dir
    data_dir = resolve_data_dir(cfg, root)
    console.print(f"Validating data in: {data_dir}")

    results = validate_all_tables(data_dir)

    has_errors = False
    for table_name, issues in results.items():
        if not issues:
            console.print(f"  [green]✓[/green] {table_name}: OK")
        else:
            for issue in issues:
                if issue.severity == Severity.ERROR:
                    has_errors = True
                    console.print(f"  [red]✗[/red] {table_name}: {issue.message}")
                elif issue.severity == Severity.WARNING:
                    console.print(f"  [yellow]![/yellow] {table_name}: {issue.message}")
                else:
                    console.print(f"  [dim]i[/dim] {table_name}: {issue.message}")

    if has_errors:
        console.print("\n[red]Validation FAILED[/red] — fix errors before proceeding.")
        raise typer.Exit(1)
    else:
        console.print("\n[green]✓ All validations passed.[/green]")


@app.command("build-features")
def build_features(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Compute price/volume features from daily data."""
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.features.pipeline import (
        run_feature_pipeline,
        save_feature_metadata,
    )
    from ashare_rank_research.utils.io import load_parquet, save_parquet

    root = _resolve_project_root()
    cli_overrides = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    from ashare_rank_research.config import resolve_data_dir
    data_dir = resolve_data_dir(cfg, root)

    daily = load_parquet(data_dir / "daily.parquet")
    adj_factor = load_parquet(data_dir / "adj_factor.parquet")

    daily_basic = None
    db_path = data_dir / "daily_basic.parquet"
    if db_path.exists():
        daily_basic = load_parquet(db_path)

    stock_basic = None
    sb_path = data_dir / "stock_basic.parquet"
    if sb_path.exists() and cfg.get("features", {}).get("include_industry", False):
        stock_basic = load_parquet(sb_path)

    features, metadata = run_feature_pipeline(
        daily=daily,
        adj_factor=adj_factor,
        daily_basic=daily_basic,
        stock_basic=stock_basic,
    )

    feat_dir = root / "data" / "features"
    save_parquet(features, feat_dir / "features.parquet", source_label="synthetic")
    save_feature_metadata(metadata, feat_dir)

    console.print(f"[green]\u2713[/green] Features built: {len(metadata)} features, "
                  f"{features['ts_code'].nunique()} stocks, "
                  f"{features['trade_date'].nunique()} dates")
    console.print(f"  Output: {feat_dir}")
    console.print("  \u26a0\ufe0f  data_source=synthetic \u2014 NOT suitable for investment decisions")


@app.command("build-dataset")
def build_dataset_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Build train/valid/test dataset from universe + features + labels."""
    import json

    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.dataset.builder import build_dataset
    from ashare_rank_research.features.base import FeatureMeta
    from ashare_rank_research.utils.io import load_parquet, save_parquet

    root = _resolve_project_root()
    cli_overrides = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    # Load inputs
    universe = load_parquet(root / "data" / "processed" / "universe.parquet")
    features = load_parquet(root / "data" / "features" / "features.parquet")
    labels = load_parquet(root / "data" / "labels" / "ranking_labels.parquet")

    # Load feature metadata
    meta_path = root / "data" / "features" / "feature_metadata.json"
    with open(meta_path, "r") as f:
        meta_raw = json.load(f)
    metadata = [FeatureMeta(**m) for m in meta_raw]

    time_cfg = cfg.get("time_split", {})
    proc_cfg = cfg.get("processor", None)

    split, processor, feat_cols = build_dataset(
        universe=universe,
        features=features,
        labels=labels,
        feature_metadata=metadata,
        time_split_cfg=time_cfg,
        processor_cfg=proc_cfg,
    )

    # Save splits
    ds_dir = root / "data" / "processed" / "dataset"
    save_parquet(split.train, ds_dir / "train.parquet", source_label="synthetic")
    save_parquet(split.valid, ds_dir / "valid.parquet", source_label="synthetic")
    save_parquet(split.test, ds_dir / "test.parquet", source_label="synthetic")

    if processor:
        processor.save(ds_dir / "processor_state.joblib")

    info = split.split_info
    console.print(f"[green]\u2713[/green] Dataset built:")
    console.print(f"  Train: {info['train_rows']} rows ({info['train_dates']} dates)")
    console.print(f"  Valid: {info['valid_rows']} rows ({info['valid_dates']} dates)")
    console.print(f"  Test:  {info['test_rows']} rows ({info['test_dates']} dates)")
    console.print(f"  Auto split: {info.get('auto_split', False)}")
    console.print(f"  Feature cols: {len(feat_cols)}")
    console.print(f"  Output: {ds_dir}")
    console.print("  \u26a0\ufe0f  data_source=synthetic \u2014 NOT suitable for investment decisions")


@app.command("build-universe")
def build_universe(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Build as-of stock universe for each trading day."""
    import json

    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.data.calendar import TradingCalendar
    from ashare_rank_research.universe.builder import UniverseBuilder
    from ashare_rank_research.universe.risk_flags import RiskFlagsProvider
    from ashare_rank_research.utils.io import load_parquet, save_parquet

    root = _resolve_project_root()
    cli_overrides = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    from ashare_rank_research.config import resolve_data_dir
    data_dir = resolve_data_dir(cfg, root)
    start = cfg["start_date"].replace("-", "")
    end = cfg["end_date"].replace("-", "")
    uni_cfg = cfg.get("universe", {})

    # Load data
    trade_cal = load_parquet(data_dir / "trade_cal.parquet")
    stock_basic = load_parquet(data_dir / "stock_basic.parquet")
    daily = load_parquet(data_dir / "daily.parquet")

    # Load risk_flags if available
    risk_flags_path = data_dir / "risk_flags.parquet"
    risk_flags_df = None
    if risk_flags_path.exists():
        risk_flags_df = load_parquet(risk_flags_path)
        if len(risk_flags_df) == 0:
            risk_flags_df = None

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
    if len(universe) == 0:
        console.print("[red]ERROR[/red]: Universe is empty for the date range.")
        raise typer.Exit(1)

    # Save
    processed_dir = root / "data" / "processed"
    save_parquet(universe, processed_dir / "universe.parquet", source_label="synthetic")

    # Summary
    summary = builder.get_universe_summary(universe)
    console.print(f"[green]✓[/green] Universe built: {summary['total_entries']} entries")
    console.print(f"  Unique stocks: {summary['unique_stocks']}")
    console.print(f"  Trading days: {summary['trading_days']}")
    console.print(f"  Daily size: min={summary['daily_size_min']}, "
                  f"max={summary['daily_size_max']}, "
                  f"mean={summary['daily_size_mean']}")
    console.print(f"  ST filter effective: {summary['risk_flags_status']['effectively_enabled']}")
    console.print("  ⚠️  data_source=synthetic — NOT suitable for investment decisions")


@app.command("train")
def train_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
    model_name: Optional[str] = typer.Option(None, "--model", help="Model name override"),
):
    """Train a ranking model and run full experiment (train + evaluate + record)."""
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.workflow.experiment import run_experiment

    root = _resolve_project_root()
    cli_overrides: dict = {}
    if mode:
        cli_overrides["mode"] = mode
    if model_name:
        cli_overrides.setdefault("model", {})["name"] = model_name

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    console.print(f"[bold]Training model: {cfg.get('model', {}).get('name', 'lgbm_ranker')}[/bold]")
    console.print(f"Mode: {cfg.get('mode', 'smoke')}")
    console.print()

    result = run_experiment(cfg, root)

    run_id = result["run_id"]
    run_dir = result["run_dir"]
    eval_results = result["eval_results"]

    # Print summary
    console.print(f"\n[green]✓[/green] Experiment complete: [bold]{run_id}[/bold]")
    console.print(f"  Artifacts: {run_dir}")

    # Show test metrics summary
    test_m = eval_results.get("test_metrics")
    if test_m:
        ic = test_m.get("ic", {})
        grp = test_m.get("group_returns", {})
        ndcg = test_m.get("ndcg", {})
        console.print(f"\n  [bold]Test Metrics:[/bold]")
        console.print(f"    IC mean:           {ic.get('ic_mean', 'N/A')}")
        console.print(f"    ICIR:              {ic.get('icir', 'N/A')}")
        console.print(f"    NDCG mean:         {ndcg.get('ndcg_mean', 'N/A')}")
        console.print(f"    Top-bottom spread: {grp.get('top_bottom_spread', 'N/A')}")

    console.print(f"\n  Report: {run_dir}/report.md")
    console.print("  ⚠️  data_source=synthetic — NOT suitable for investment decisions")

    # Update research log
    from ashare_rank_research.config import resolve_data_source
    from ashare_rank_research.recorder.research_log import append_experiment_entry
    append_experiment_entry(
        project_root=root,
        run_id=run_id,
        model_name=result["model_name"],
        mode=cfg.get("mode", "smoke"),
        data_source=resolve_data_source(cfg),
        eval_results=eval_results,
    )


@app.command("evaluate")
def evaluate_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Specific run ID to re-evaluate"),
):
    """Evaluate the most recent or specified experiment run."""
    import json

    from ashare_rank_research.recorder.recorder import load_registry

    root = _resolve_project_root()

    if run_id is None:
        reg = load_registry(root)
        if reg.empty:
            console.print("[red]No experiments found. Run 'train' first.[/red]")
            raise typer.Exit(1)
        run_id = reg.iloc[-1]["run_id"]

    run_dir = root / "experiments" / "runs" / run_id
    if not run_dir.exists():
        console.print(f"[red]Run directory not found: {run_dir}[/red]")
        raise typer.Exit(1)

    # Load and display metrics
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        console.print(f"[red]No metrics.json found in {run_dir}[/red]")
        raise typer.Exit(1)

    with open(metrics_path) as f:
        metrics = json.load(f)

    console.print(f"\n[bold]Evaluation for: {run_id}[/bold]\n")
    for split in ["train", "valid", "test"]:
        m = metrics.get(split)
        if not m:
            continue
        ic = m.get("ic", {})
        grp = m.get("group_returns", {})
        ndcg_s = m.get("ndcg", {})
        prec = m.get("precision_at_top", {})

        emphasis = " ⭐" if split == "test" else ""
        console.print(f"  [bold]{split.upper()}{emphasis}[/bold]")
        console.print(f"    IC mean:           {ic.get('ic_mean', 'N/A')}")
        console.print(f"    ICIR:              {ic.get('icir', 'N/A')}")
        console.print(f"    IC pos ratio:      {ic.get('ic_positive_ratio', 'N/A')}")
        console.print(f"    NDCG mean:         {ndcg_s.get('ndcg_mean', 'N/A')}")
        console.print(f"    Top Q return:      {grp.get('top_quantile_return', 'N/A')}")
        console.print(f"    Bottom Q return:   {grp.get('bottom_quantile_return', 'N/A')}")
        console.print(f"    Top-bottom spread: {grp.get('top_bottom_spread', 'N/A')}")
        console.print(f"    Precision@Top:     {prec.get('precision_at_top', 'N/A')}")
        console.print()

    console.print(f"  Full report: {run_dir}/report.md")


@app.command("make-report")
def make_report_cmd(
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Specific run ID"),
):
    """Regenerate report.md for an experiment run."""
    import json

    from ashare_rank_research.recorder.recorder import load_registry
    from ashare_rank_research.workflow.report import generate_report_md

    root = _resolve_project_root()

    if run_id is None:
        reg = load_registry(root)
        if reg.empty:
            console.print("[red]No experiments found.[/red]")
            raise typer.Exit(1)
        run_id = reg.iloc[-1]["run_id"]

    run_dir = root / "experiments" / "runs" / run_id
    metrics_path = run_dir / "metrics.json"
    config_path = run_dir / "config.yaml"

    if not metrics_path.exists():
        console.print(f"[red]metrics.json not found in {run_dir}[/red]")
        raise typer.Exit(1)

    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(metrics_path) as f:
        metrics = json.load(f)

    # Reconstruct eval_results format
    eval_results = {}
    for split in ["train", "valid", "test"]:
        eval_results[f"{split}_metrics"] = metrics.get(split)
    eval_results["model_params"] = metrics.get("model_params", {})
    eval_results["feature_importance"] = None  # Not re-loaded for simplicity

    report = generate_report_md(
        run_id=run_id,
        cfg=cfg,
        eval_results=eval_results,
    )

    report_path = run_dir / "report.md"
    with open(report_path, "w") as f:
        f.write(report)

    console.print(f"[green]✓[/green] Report regenerated: {report_path}")


@app.command("backtest")
def backtest_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Specific experiment run ID"),
):
    """Run lightweight research backtest using model predictions.

    ⚠️  RESEARCH-only — NOT suitable for live trading.
    """
    import json

    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.utils.io import save_parquet
    from ashare_rank_research.workflow.backtest import run_backtest_workflow

    root = _resolve_project_root()
    cli_overrides: dict = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    console.print("[bold]Running research backtest[/bold]")
    console.print(f"Mode: {cfg.get('mode', 'smoke')}")
    bt_cfg = cfg.get('backtest', {})
    console.print(f"Top K: {bt_cfg.get('top_k', 10)}, Holding: {bt_cfg.get('holding_period', 5)} days")
    console.print(f"Enforce price limit: {bt_cfg.get('enforce_price_limit', False)}")
    console.print()

    result = run_backtest_workflow(cfg, root, run_id=run_id)
    summary = result["summary"]
    source_run = result["source_run_id"]

    # Save backtest artifacts to the source experiment run directory
    run_dir = root / "experiments" / "runs" / source_run
    if run_dir.exists():
        # Equity curve
        ec = result["equity_curve"]
        if not ec.empty:
            save_parquet(ec, run_dir / "backtest_equity_curve.parquet", source_label="synthetic")

        # Position log
        plog = result["position_log"]
        if not plog.empty:
            save_parquet(plog, run_dir / "backtest_position_log.parquet", source_label="synthetic")

        # Summary JSON
        with open(run_dir / "backtest_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

        console.print(f"Artifacts saved to: {run_dir}")

    # Update registry with backtest metrics
    _update_registry_backtest(root, source_run, summary)

    # Print summary
    console.print(f"\n[green]✓[/green] Backtest complete (source run: [bold]{source_run}[/bold])")
    console.print(f"\n  [bold]Summary:[/bold]")
    console.print(f"    Total batches:       {summary.get('total_batches', 0)}")
    console.print(f"    Cumulative return:   {summary.get('cumulative_return', 0):.4f}")
    console.print(f"    Annual return:       {summary.get('annual_return', 0):.4f}")
    console.print(f"    Volatility:          {summary.get('volatility', 0):.4f}")
    console.print(f"    Max drawdown:        {summary.get('max_drawdown', 0):.4f}")
    console.print(f"    Win rate:            {summary.get('win_rate', 0):.4f}")
    console.print(f"    Avg holding return:  {summary.get('average_holding_return', 0):.6f}")
    console.print(f"    Skipped buys:        {summary.get('total_skipped_buys', 0)}")
    console.print(f"    Delayed sells:       {summary.get('total_delayed_sells', 0)}")
    console.print(f"    Unresolved:          {summary.get('total_unresolved', 0)}")
    console.print(f"    Benchmark:           {summary.get('benchmark', 'N/A')}")
    console.print("\n  ⚠️  data_source=synthetic — RESEARCH ONLY, not suitable for investment decisions")


def _update_registry_backtest(project_root, run_id: str, summary: dict):
    """Update registry.csv with backtest columns for the given run."""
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


# ================================================================
# Real-data: download-data
# ================================================================


@app.command("download-data")
def download_data_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
):
    """Download real Tushare data (requires TUSHARE_TOKEN env var).

    Saves parquet files to data/raw/tushare/.
    Token is NEVER logged or printed.
    """
    from ashare_rank_research.config import ConfigResolver, resolve_data_dir, resolve_data_source
    from ashare_rank_research.data.downloader import TushareDownloadError, download_real_data

    root = _resolve_project_root()
    cli_overrides: dict = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    data_source = resolve_data_source(cfg)
    if data_source != "tushare":
        console.print("[yellow]Warning[/yellow]: data_source.provider is not 'tushare'. "
                      "This command downloads real Tushare data.")
        console.print("Consider using --config with data_source.provider=tushare.")

    output_dir = resolve_data_dir(cfg, root)
    console.print(f"[bold]Downloading real Tushare data[/bold]")
    console.print(f"  Output: {output_dir}")
    console.print(f"  Date range: {cfg['start_date']} to {cfg['end_date']}")
    console.print(f"  Stocks: ~{cfg.get('real_smoke', {}).get('num_stocks', 30)} (smoke sample)")
    console.print()

    try:
        paths = download_real_data(cfg, output_dir)
        console.print(f"\n[green]✓ Download complete[/green]: {len(paths)} tables")
        for name, path in paths.items():
            console.print(f"  {name}: {path}")
        console.print("\n  ⚠️  Token not printed. See download_manifest.json for details.")
    except TushareDownloadError as e:
        console.print(f"\n[red]Download failed[/red]: {e}")
        raise typer.Exit(1)


# ================================================================
# Batch 5: run-pipeline + iterate-once
# ================================================================


@app.command("run-pipeline")
def run_pipeline_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
    skip_data: bool = typer.Option(False, "--skip-data", help="Skip data acquisition stage"),
):
    """Execute full pipeline: mock-data → validate → universe → labels → features → dataset → train → backtest.

    ⚠️  Default is smoke mode. Full mode requires explicit --mode full.
    """
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.workflow.pipeline import run_pipeline

    root = _resolve_project_root()
    cli_overrides: dict = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    from ashare_rank_research.config import resolve_data_source
    actual_mode = cfg.get("mode", "smoke")
    data_source = resolve_data_source(cfg)
    console.print(f"[bold]Running full pipeline[/bold] (mode={actual_mode}, data_source={data_source})")
    console.print()

    result = run_pipeline(cfg, root, skip_data=skip_data)

    run_id = result["run_id"]
    bt = result.get("backtest_summary", {})
    eval_res = result.get("eval_results", {})
    test_m = eval_res.get("test_metrics") or {}
    ic = test_m.get("ic", {})

    console.print(f"\n[green]✓ Pipeline complete[/green]: [bold]{run_id}[/bold]")
    console.print(f"  Data source: {data_source}")
    console.print(f"\n  [bold]Test Metrics:[/bold]")
    console.print(f"    IC mean:           {ic.get('ic_mean', 'N/A')}")
    console.print(f"    ICIR:              {ic.get('icir', 'N/A')}")
    console.print(f"\n  [bold]Backtest:[/bold]")
    console.print(f"    Cumulative return: {bt.get('cumulative_return', 'N/A')}")
    console.print(f"    Annual return:     {bt.get('annual_return', 'N/A')}")
    console.print(f"    Max drawdown:      {bt.get('max_drawdown', 'N/A')}")
    console.print(f"\n  Artifacts: experiments/runs/{run_id}/")
    console.print(f"  ⚠️  data_source={data_source} — RESEARCH ONLY")

    # Update research log
    from ashare_rank_research.recorder.research_log import append_experiment_entry
    append_experiment_entry(
        project_root=root,
        run_id=run_id,
        model_name=result.get("eval_results", {}).get("model_params", {}).get("model_name", "unknown"),
        mode=actual_mode,
        data_source=data_source,
        eval_results=eval_res,
    )


@app.command("iterate-once")
def iterate_once_cmd(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config overlay YAML path"),
    mode: Optional[str] = typer.Option(None, "--mode", "-m", help="smoke or full"),
    hypothesis: Optional[str] = typer.Option(None, "--hypothesis", "-H", help="Specific hypothesis ID to test"),
):
    """Run a single-hypothesis experiment iteration.

    Reads the current best experiment, selects the next untested hypothesis,
    applies the config change, runs train + evaluate + backtest, and compares
    results against the previous best.

    ⚠️  Default is smoke mode. Only ONE change per iteration.
    """
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.workflow.experiment import HYPOTHESIS_POOL, iterate_once

    root = _resolve_project_root()
    cli_overrides: dict = {}
    if mode:
        cli_overrides["mode"] = mode

    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=root,
    )
    cfg = resolver.resolve()

    if hypothesis:
        known = [h["id"] for h in HYPOTHESIS_POOL]
        if hypothesis not in known:
            console.print(f"[red]Unknown hypothesis: {hypothesis}[/red]")
            console.print(f"Available: {known}")
            raise typer.Exit(1)

    console.print("[bold]iterate-once[/bold]: Single-hypothesis experiment iteration")
    console.print(f"Mode: {cfg.get('mode', 'smoke')}")
    if hypothesis:
        console.print(f"Hypothesis: {hypothesis}")
    console.print()

    result = iterate_once(cfg, root, hypothesis_id=hypothesis)

    # Display result
    console.print(f"\n{'=' * 60}")
    console.print(f"[bold]Iteration Result[/bold]")
    console.print(f"{'=' * 60}")
    console.print(f"  Run ID:      {result['run_id']}")
    console.print(f"  Hypothesis:  [bold]{result['hypothesis_id']}[/bold]")
    console.print(f"  Change:      {result['implementation']}")
    console.print(f"  Outcome:     [bold]{result['conclusion_hint']}[/bold]")
    console.print(f"  Status:      {result['status']}")

    # Metrics diff
    diff = result.get("diff", {})
    if diff:
        console.print(f"\n  [bold]Metrics Comparison (Test):[/bold]")
        console.print(f"  {'Metric':<22} {'Before':>10} {'After':>10} {'Delta':>10}")
        console.print(f"  {'-' * 54}")
        for key, d in diff.items():
            delta_str = f"{d['delta']:+.4f}"
            color = "green" if d['delta'] > 0 else "red" if d['delta'] < 0 else "dim"
            console.print(f"  {key:<22} {d['before']:>10.4f} {d['after']:>10.4f} [{color}]{delta_str:>10}[/{color}]")

    # Backtest
    bt = result.get("backtest_summary", {})
    if bt:
        console.print(f"\n  [bold]Backtest:[/bold]")
        for k, v in bt.items():
            if v is not None:
                console.print(f"    {k:<22} {v:.4f}")

    console.print(f"\n  Leakage risk: {result.get('leakage_risk', 'N/A')}")
    console.print(f"  Next action:  {result.get('next_action', 'N/A')}")
    console.print(f"\n  Artifacts: experiments/runs/{result['run_id']}/")
    console.print("  ⚠️  data_source=synthetic — RESEARCH ONLY")


@app.command("qa-audit")
def qa_audit_cmd(
    config: str = typer.Option("configs/smoke.yaml", help="Config file path"),
    mode: str = typer.Option("smoke", help="Run mode: smoke / full"),
    run_id: Optional[str] = typer.Option(None, help="Associate with a specific run_id"),
    output: Optional[str] = typer.Option(None, help="Custom output path for audit report"),
) -> None:
    """Generate a QA audit report for the current data."""
    from ashare_rank_research.config import ConfigResolver
    from ashare_rank_research.workflow.qa_audit import save_qa_audit

    project_root = _resolve_project_root()
    cli_overrides = {"mode": mode}
    resolver = ConfigResolver(
        config_path=config,
        cli_overrides=cli_overrides,
        project_root=project_root,
    )
    cfg = resolver.resolve()

    output_path = Path(output) if output else None
    report_path = save_qa_audit(cfg, project_root, run_id=run_id, output_path=output_path)

    console.print(f"\n✓ QA audit report saved: {report_path}")
    console.print("  Review it for data quality issues and ST filter status.")


if __name__ == "__main__":
    app()
