# Experiment Register

This document tracks all experiment runs. See `experiments/registry.csv` for machine-readable format.

## Experiment 1: lgbm_ranker_smoke (Batch 3 baseline)

- **Run ID**: `lgbm_ranker_smoke_20260501_003957`
- **Date**: 2026-05-01
- **Model**: LGBMRanker (lambdarank, n_estimators=200, num_leaves=31)
- **Data Source**: synthetic (mock, seed=42)
- **Mode**: smoke
- **Status**: smoke_only — engineering validation only

### Key Metrics (Test)

| Metric | Value |
|--------|-------|
| IC mean | 0.0943 |
| ICIR | 0.4328 |
| IC positive ratio | 66.7% |
| NDCG@10 mean | 0.6880 |
| Top quantile return | 0.0073 |
| Bottom quantile return | -0.0019 |
| Top-bottom spread | 0.0092 |
| Precision@Top10% | 33.3% |

### Notes

- First experiment run — establishes smoke pipeline baseline.
- Data is fully synthetic. These metrics are for engineering validation only.
- Model shows expected overfitting on train (IC=0.96) vs test (IC=0.09).
- Pipeline end-to-end verified: data → features → dataset → train → evaluate → report.
- Next step: Batch 4 (lightweight backtesting).

---
## Experiment: lgbm_ranker_smoke_20260501_011209

- **Hypothesis**: `increase_n_estimators` — Increasing LGBMRanker n_estimators from 200 to 400 may improve ranking quality by allowing the model to learn more complex patterns.
- **Implementation**: model.lgbm_params.n_estimators: 200 → 400
- **Status**: smoke_only
- **Outcome**: degraded
- **Data Source**: synthetic

### Metrics Comparison (Test)

| Metric | Before | After | Delta |
|--------|--------|-------|-------|
| ic_mean | 0.0943 | -0.1418 | -0.2362 |
| icir | 0.4328 | -0.5773 | -1.0101 |
| ndcg_mean | 0.6880 | 0.5722 | -0.1158 |
| top_bottom_spread | 0.0092 | -0.0249 | -0.0341 |
| top_q_return | 0.0073 | -0.0079 | -0.0151 |
| precision_at_top | 0.3333 | 0.1667 | -0.1667 |

### Backtest Summary

| Metric | Value |
|--------|-------|
| cumulative_return | -0.0155 |
| annual_return | -0.0829 |
| max_drawdown | -0.0527 |
| win_rate | 0.4444 |

### Notes

- Leakage risk: Low — same feature set, same time split, same pipeline.
- Next action: Metrics degraded with 'increase_n_estimators'. Revert this change. Try the next hypothesis from the pool.

---
## Experiment: lgbm_ranker_smoke_20260501_013713

- **Hypothesis**: `reduce_learning_rate` — Reducing learning_rate from 0.05 to 0.02 may reduce overfitting and improve test-set IC stability.
- **Implementation**: model.lgbm_params.learning_rate: 0.05 → 0.02
- **Status**: smoke_only
- **Outcome**: degraded
- **Data Source**: synthetic

### Metrics Comparison (Test)

| Metric | Before | After | Delta |
|--------|--------|-------|-------|
| ic_mean | 0.0943 | 0.0215 | -0.0728 |
| icir | 0.4328 | 0.0967 | -0.3361 |
| ndcg_mean | 0.6880 | 0.5960 | -0.0920 |
| top_bottom_spread | 0.0092 | -0.0068 | -0.0160 |
| top_q_return | 0.0073 | -0.0149 | -0.0221 |
| precision_at_top | 0.3333 | 0.2130 | -0.1204 |

### Backtest Summary

| Metric | Value |
|--------|-------|
| cumulative_return | -0.6026 |
| annual_return | -0.5745 |
| max_drawdown | -0.6015 |
| win_rate | 0.4074 |

### Notes

- Leakage risk: Low — same feature set, same time split, same pipeline.
- Next action: Metrics degraded with 'reduce_learning_rate'. Revert this change. Try the next hypothesis from the pool.
