# A-Share Daily Cross-Sectional Ranking Research

A local MVP system for A-share daily cross-sectional ranking research.
Built for reproducible experiments, anti-leakage discipline, and iterative improvement.

> ⚠️ **Research only.** This project is not investment advice and must not be
> connected to live trading systems.

## Quick Start (Smoke Mode)

```bash
# 1. Install in dev mode
cd ashare_rank_research
pip install -e ".[dev]"

# 2. Initialize project directories
python -m ashare_rank_research.cli init

# 3. Generate synthetic mock data (no Tushare token needed)
python -m ashare_rank_research.cli generate-mock-data --config configs/smoke.yaml

# 4. Build forward-return and ranking labels
python -m ashare_rank_research.cli build-labels --config configs/smoke.yaml

# 5. Run tests
pytest tests/test_mock_data_contract.py -v
pytest tests/test_label_forward_return.py -v
```

## Data Source

- **Smoke mode (default)**: Uses synthetic mock data. No Tushare token required.
- **Full mode**: Requires a real Tushare Pro token in `TUSHARE_TOKEN` env var.
  Full mode is NEVER started automatically — user must explicitly request it.

All mock/synthetic data is clearly labeled `data_source=synthetic` in outputs,
snapshots, and logs.

## Forward Return Formula

```
forward_return_1o_5c = close_exit * adj_factor_exit / (open_entry * adj_factor_entry) - 1
```

- `entry_date` = T+1 (next **trading day**, not calendar day)
- `exit_date` = T+5 (5th **trading day** after T)
- Missing entry open or exit close → label = NaN

## Ranking Labels

| Field | Description |
|-------|-------------|
| `forward_return_1o_5c` | Raw forward return (for evaluation only, NOT regression target) |
| `label_rank_pct` | Percentile rank within trade_date (0–1, higher = better) |
| `label_quantile` | Integer bucket 0..4 (higher = better future return) |
| `group_id` | Trade date identifier |
| `group_size` | Number of valid samples on that trade date |

## Project Structure

```
ashare_rank_research/
├── configs/          # YAML configuration files
├── data/             # Data storage (raw/mock, labels, snapshots)
├── docs/             # Documentation
├── src/ashare_rank_research/  # Source code
│   ├── cli.py        # CLI entry point
│   ├── config.py     # Config loader with deep merge
│   ├── data/         # Calendar, mock generator, Tushare client
│   ├── labels/       # Forward return & ranking labels
│   └── utils/        # Logging, I/O
└── tests/            # Test suite
```

## Anti-Leakage Rules

See [docs/leakage_policy.md](docs/leakage_policy.md) for the full policy.

Key P0 rules:
- No future information in features
- No survivorship bias in stock universe
- No current-state ST backfill
- Label dates use trading calendar only
- Train-only processor fitting

## Batch Implementation Plan

| Batch | Scope | Status |
|-------|-------|--------|
| 1A | Skeleton + mock data + labels | ✅ Done |
| 1B | As-of universe + data validation | TODO |
| 2 | Features + dataset + time split | TODO |
| 3 | Models + evaluation + report | TODO |
| 4 | Lightweight backtest | TODO |
| 5 | Iterate-once + experiment loop | TODO |

## Configuration

Configs are merged with this priority (highest wins):
1. CLI arguments
2. Mode overlay (`configs/smoke.yaml` or `configs/full.yaml`)
3. Base config (`configs/default.yaml`)

## License

Research use only.
