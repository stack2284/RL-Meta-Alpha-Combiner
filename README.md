# ST-GNN Statistical Arbitrage Engine

This repo trains and backtests a spatial-temporal GNN for cross-sectional stock ranking on the NASDAQ-100 universe.

The model predicts relative scores (not point return forecasts), then converts them into a daily long/short portfolio.

## What It Does

At a high level:

1. Build per-stock time-series features from OHLCV data.
2. Build a daily multi-relational graph over the universe:
   - sector edges
   - supply chain edges
   - correlation edges (regime-aware threshold)
3. Train an ST-GNN with walk-forward cross-validation.
4. Convert scores into quintile long/short weights.
5. Backtest with transaction and borrow costs.
6. Save rankings and a performance report for the dashboard.

## Model Summary

- Temporal encoder: GRU or Transformer over a 20-day feature window.
- Spatial encoder: R-GAT over multi-relational edges.
- Head: MLP that outputs one score per stock.
- Losses: pairwise ranking loss + IC loss + turnover penalty.

### Architecture Diagram (ASCII)

```text
Input Data
---------
Daily OHLCV panel (NASDAQ-100)
    -> feature engineering (ret_1d, ret_5d, ret_20d, vol_10d, vol_20d, log_volume, log_dollar_volume)
    -> cross-sectional normalization by date
    -> target_ret_1d + target_rank


Per-Sample Model Input
----------------------
x_window:   [B, N, T, F]
            B = batch size
            N = number of stocks
            T = lookback window (default 20)
            F = features per stock (default 7)

edge_index: List[B], each tensor [2, E_b]
edge_type:  List[B], each tensor [E_b]
edge_weight:List[B], each tensor [E_b]

Edge types:
  0 = Sector (static)
  1 = Supply Chain (semi-static)
  2 = Correlation (dynamic, regime-aware threshold)


Forward Pipeline
----------------
                          +----------------------------------------------+
                          |              Temporal Encoder                 |
                          |   GRU or Transformer (configurable)          |
                          |   Input : [B, N, T, F]                       |
                          |   Output: [B, N, H_t]                        |
                          +-------------------------+--------------------+
                                                    |
                                                    v
                          +----------------------------------------------+
                          |              Spatial Encoder                  |
                          |     Multi-Relational R-GAT (2 layers)        |
                          |     Processes each graph in batch separately  |
                          |     Input : [N, H_t], edge_index, edge_type  |
                          |     Output: [N, H_s] per sample              |
                          +-------------------------+--------------------+
                                                    |
                                                    v
                          +----------------------------------------------+
                          |               Prediction Head                |
                          |                MLP + Dropout                |
                          |         Input : [B, N, H_s]                 |
                          |         Output: [B, N] score per stock      |
                          +-------------------------+--------------------+
                                                    |
                                                    v
Ranking + Portfolio Construction
--------------------------------
scores -> sort cross-sectionally per day
      -> top quintile long, bottom quintile short
      -> gross exposure and sector constraints
      -> transaction cost + borrow cost adjusted P&L


Training Objective
------------------
Total Loss = w_rank * PairwiseRankLoss
           + w_ic   * ICLoss
           + w_turn * TurnoverPenalty

Walk-forward CV:
  expanding train window + embargo + out-of-sample validation folds
```

## Quick Start

```bash
# install dependencies
pip install -r requirements.txt

# 1) download raw data
python -m scripts.download_data

# 2) build features
python -c "from src.data.features import process_all_features; process_all_features()"

# 3) build graph snapshots
python -m scripts.build_graphs

# 4) train
python -m scripts.train

# 5) backtest
python -m scripts.backtest

# 6) launch dashboard
streamlit run dashboard/app.py
```

## File Structure

```text
RL-Meta-Alpha-Combiner/
├── configs/
│   └── default.yaml                # training, model, graph, portfolio config
├── scripts/
│   ├── download_data.py            # pulls OHLCV data from yfinance
│   ├── build_graphs.py             # precomputes graph_YYYYMMDD.pt snapshots
│   ├── train.py                    # walk-forward training entrypoint
│   ├── backtest.py                 # out-of-sample backtest + tearsheet
│   └── generate_explanations.py    # optional explainability export
├── src/
│   ├── data/
│   │   ├── features.py
│   │   ├── graph_builder.py
│   │   ├── dataset.py
│   │   └── universe.py
│   ├── models/
│   │   ├── temporal_encoder.py
│   │   ├── spatial_encoder.py
│   │   ├── heads.py
│   │   └── stgnn.py
│   ├── losses/
│   │   ├── rank_loss.py
│   │   └── ic_loss.py
│   ├── training/
│   │   ├── trainer.py
│   │   └── validation.py
│   ├── portfolio/
│   │   ├── constructor.py
│   │   ├── backtester.py
│   │   └── metrics.py
│   ├── explain/
│   │   └── explainer.py
│   └── utils/
│       ├── helpers.py
│       └── regime.py
├── dashboard/
│   ├── app.py                      # Streamlit app
│   └── tearsheet.html              # generated QuantStats report
├── tests/
│   ├── test_features.py
│   ├── test_graph_builder.py
│   ├── test_model.py
│   ├── test_losses.py
│   └── test_portfolio.py
├── data/
│   ├── raw/                        # downloaded parquet data
│   └── processed/                  # features, graphs, models, returns, rankings
├── requirements.txt
└── README.md
```

## Configuration

Main config file: `configs/default.yaml`

Important sections:
- `data`: lookback and feature list
- `graph`: correlation window and regime thresholds
- `model`: temporal/spatial/head dimensions and architecture
- `training`: optimizer, scheduler, loss weights, early stopping
- `portfolio`: quantiles, exposure, sector limits, costs

## Outputs

After a full run, key artifacts are written to `data/processed/`:

- `features.parquet`
- `graphs/graph_YYYYMMDD.pt`
- `models/best_model_fold_*.pt`
- `strategy_returns.csv`
- `daily_rankings.parquet`
- `explanations.json` (if explanation script is run)

Backtest report:
- `dashboard/tearsheet.html`

## Repository Layout

```text
configs/           runtime configuration
scripts/           entrypoints (download, graph build, train, backtest)
src/data/          universe, features, graph builder, dataset
src/models/        temporal encoder, spatial encoder, ST-GNN, head
src/losses/        ranking and IC losses
src/training/      trainer and walk-forward split logic
src/portfolio/     portfolio construction, backtester, metrics
src/explain/       explanation utilities
dashboard/         Streamlit app + generated report
tests/             unit tests
```

## Notes

- Designed to run on Apple Silicon (MPS), CUDA, or CPU.
- Network-dependent steps (benchmark fetch, yfinance calls) can fail in restricted environments.
- If `supply_chain.csv` is empty or missing, supply-chain edges are skipped.

## Tests

```bash
pytest -q
```

## License

MIT
