# ST-GNN Statistical Arbitrage Engine (`stgnn-stat-arb`)

A PyTorch / PyTorch Geometric pipeline for training and backtesting a Spatial-Temporal Graph Neural Network (ST-GNN) that ranks NASDAQ-100 stocks cross-sectionally and builds a daily long/short quintile portfolio.

> **Important note on saved artefacts and results:**
> Tracked files under `data/processed/` (`strategy_returns.csv`, `explanations.json`) and `wandb/` come from the **old leaky pipeline** (full-sample HMM regime detection, early-stopping validation windows reused as backtest windows, unnormalized sector neutrality, and a shuffled-batch turnover penalty). **No trading, accuracy, or speed results are claimed in this repository.** To evaluate the fixed pipeline, regenerate features, graphs, models, and backtest outputs from scratch.

## How It Works

1. **Data & features** (`scripts/download_data.py`, `src/data/features.py`):
   Downloads daily OHLCV data for a hardcoded list of 100 NASDAQ-100 tickers via `yfinance`, computes 7 features (`ret_1d`, `ret_5d`, `ret_20d`, `vol_10d`, `vol_20d`, `log_volume`, `log_dollar_volume`), preserves un-normalized `raw_ret_1d` for rolling return correlations, cross-sectionally z-scores the 7 model features per day, and builds next-day return targets (`target_ret_1d`, `target_rank`).
2. **Causal regime detection & daily multi-relational graphs** (`src/utils/regime.py`, `src/data/graph_builder.py`, `scripts/build_graphs.py`):
   - `RegimeDetector` fits a 2-state `GaussianHMM` on expanding past-only windows of daily returns and 10-day rolling volatility (refitted periodically) and decodes each day using only observations up to that date (`0 = calm`, `1 = volatile`).
   - `GraphBuilder` builds daily snapshots (`graph_YYYYMMDD.pt`) with three edge types:
     - `0` = static GICS sector edges (`src/utils/helpers.py`)
     - `1` = static supply-chain edges from `data/supply_chain.csv` (skipped if missing or empty)
     - `2` = dynamic trailing-window rolling correlation edges computed on raw daily returns (`raw_ret_1d` / `Close.pct_change()`), thresholded by the causal regime (`0.80` calm / `0.60` volatile by default).
3. **Model architecture** (`src/models/`):
   - **Inputs**: `x_window` of shape `[B, N, T, F]` (default `T=20`, `F=7`), plus per-day `edge_indices` and `edge_types`.
   - **Temporal encoder** (`src/models/temporal_encoder.py`): 2-layer GRU (default) or Transformer with Rotary Positional Encoding (`RotaryPositionalEncoding`).
   - **Spatial encoder** (`src/models/spatial_encoder.py`): 2-layer `RGATConv` with a linear residual skip connection (`skip_layer`).
   - **Prediction head** (`src/models/heads.py`): 2-layer MLP with ReLU and dropout outputting one unbounded score per stock `[B, N]`.
4. **Training & walk-forward splits** (`src/training/validation.py`, `src/training/trainer.py`, `scripts/train.py`):
   - `PurgedWalkForwardCV` produces expanding 6-tuple splits `(train_start, train_end, val_start, val_end, test_start, test_end)` with purged embargo gaps between train/val and val/test, and non-overlapping test windows across folds.
   - Models are trained on `train` and early-stopped by validation RankIC on `val`; `test` is never touched during training.
   - Training loss combines `PairwiseRankLoss`, `ICLoss`, and an L1 turnover penalty computed **only between consecutive trading days** (with `shuffle=False`).
   - Weights & Biases logging is **off by default** (`training.use_wandb: false`).
5. **Portfolio construction & backtesting** (`src/portfolio/constructor.py`, `src/portfolio/backtester.py`, `scripts/backtest.py`):
   - `QuintilePortfolioConstructor` goes long the top quintile and short the bottom quintile, then iteratively enforces per-sector net exposure within `±sector_neutrality_limit` using multiplicative scaling (no position sign flips) and renormalizes longs/shorts toward `gross_exposure` and `net_exposure_target`. When `max_position_weight` is set, per-stock `|weight|` is also capped while redistributing clipped weight to uncapped positions on the same side.
   - `Backtester.run_full_backtest` evaluates saved fold checkpoints strictly on the untouched `(test_start, test_end)` windows, aligns tickers directly from `STGNNDataset`, carries portfolio weights across fold boundaries, and deducts daily transaction costs and short borrow costs.

## Setup

Requires Python `>= 3.10`.

```bash
# Editable install with dev/test tools
pip install -e ".[dev]"

# Or install runtime dependencies directly
pip install -r requirements.txt
```

## Run the Full Pipeline

All commands should be run from the repository root. Steps 1, 3 (SPY regime download), 5 (benchmark download), and 7 (benchmark download) require network access via `yfinance`.

```bash
# 1) Download raw OHLCV data -> data/raw/nasdaq100_ohlcv.parquet
python -m scripts.download_data

# 2) Build features -> data/processed/features.parquet
python -m src.data.features

# 3) Precompute daily graph snapshots -> data/processed/graphs/
python -m scripts.build_graphs

# 4) Train walk-forward folds -> data/processed/models/best_model_fold_*.pt
#    (W&B is off by default; set USE_WANDB=1 or training.use_wandb: true to enable)
python -m scripts.train

# 5) Backtest on untouched OOS test windows -> data/processed/strategy_returns.csv,
#    data/processed/daily_rankings.parquet, dashboard/tearsheet.html
python -m scripts.backtest

# 6) Optional: export gradient-based explanations -> data/processed/explanations.json
python -m scripts.generate_explanations

# 7) Launch Streamlit dashboard
streamlit run dashboard/app.py
```

## Tests

The test suite runs completely offline on small synthetic datasets (no network, no W&B):

```bash
pytest -q
```

## Project Layout

```text
stgnn-stat-arb/
├── .github/workflows/ci.yml        # GitHub Actions offline pytest workflow
├── configs/
│   └── default.yaml                # Data, graph, model, training, and portfolio config
├── scripts/
│   ├── download_data.py            # Downloads NASDAQ-100 OHLCV data from yfinance
│   ├── build_graphs.py             # Precomputes daily graph_YYYYMMDD.pt snapshots
│   ├── train.py                    # Purged walk-forward training (train + early-stop val)
│   ├── backtest.py                 # Untouched OOS test backtest + QuantStats tearsheet
│   └── generate_explanations.py    # Gradient-based edge importance export
├── src/
│   ├── data/
│   │   ├── universe.py             # Ticker <-> node index mapping
│   │   ├── features.py             # Feature engineering and cross-sectional z-scoring
│   │   ├── graph_builder.py        # Multi-relational daily graph builder
│   │   └── dataset.py              # Sliding-window PyTorch Dataset and collate_fn
│   ├── models/
│   │   ├── temporal_encoder.py     # GRU and Transformer (with RoPE) encoders
│   │   ├── spatial_encoder.py      # 2-layer R-GAT with residual skip connection
│   │   ├── heads.py                # MLP score head
│   │   └── stgnn.py                # Combined ST-GNN model
│   ├── losses/
│   │   ├── rank_loss.py            # Pairwise ranking loss
│   │   └── ic_loss.py              # Pearson IC loss and Spearman RankIC helper
│   ├── training/
│   │   ├── validation.py           # PurgedWalkForwardCV (train / val / test splits)
│   │   └── trainer.py              # Training loop, early stopping, consecutive-day turnover penalty
│   ├── portfolio/
│   │   ├── constructor.py          # Quintile long/short weights + sector neutrality
│   │   ├── backtester.py           # Walk-forward OOS backtester with TC and borrow costs
│   │   └── metrics.py              # Return, risk, drawdown, and benchmark metrics
│   ├── explain/
│   │   └── explainer.py            # Gradient-based stock/edge explanations
│   └── utils/
│       ├── helpers.py              # Device/seed helpers and static GICS sector map
│       └── regime.py               # Causal expanding-window GaussianHMM regime detector
├── dashboard/
│   └── app.py                      # Streamlit dashboard
├── tests/
│   ├── test_features.py
│   ├── test_regime.py
│   ├── test_graph_builder.py
│   ├── test_model.py
│   ├── test_losses.py
│   ├── test_portfolio.py
│   └── test_training_and_backtest.py
├── pyproject.toml
└── requirements.txt
```

## Known Limits

- **Survivorship bias**: `scripts/download_data.py` uses a fixed list of 100 (~2024) NASDAQ-100 tickers and `src/utils/helpers.py` uses a static GICS sector map rather than point-in-time historical constituents.
- **Unused `edge_weight`**: `GraphBuilder` and `STGNNDataset` save and collate `edge_weight`, but `MultiRelationalSpatialEncoder` (`RGATConv`) and `STGNN.forward` do not currently pass edge weights into message passing.
- **RoPE placement in Transformer**: `TransformerTemporalEncoder` applies `RotaryPositionalEncoding` to projected token embeddings before PyTorch's `nn.TransformerEncoder` rather than inside per-head attention Q/K projections.
- **Unused config keys**: `model.skip_connection`, `model.spatial_encoder.heads_layer2`, `training.sample_decay_rate` (`STGNNTrainer._compute_sample_weights` is not called in `train_epoch`), and `portfolio.rebalance_frequency` are declared in `configs/default.yaml` but are not wired into runtime execution.
- **Network dependencies**: Downloading OHLCV data, fetching SPY in `RegimeDetector` when no local price series is provided, and benchmark comparisons in `scripts/backtest.py` / `dashboard/app.py` depend on `yfinance`.
- **Legacy tracked files**: Tracked files in `data/processed/` and `wandb/` remain from earlier runs before `.gitignore` was updated and should be treated as stale.

## License

MIT
