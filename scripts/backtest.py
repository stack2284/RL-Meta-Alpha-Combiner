#!/usr/bin/env python3
# scripts/backtest.py
"""
Out-of-sample backtesting for the ST-GNN strategy.
Uses the modular Backtester class and generates QuantStats tearsheets.

Usage:
    python -m scripts.backtest
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import torch
import pandas as pd
import numpy as np
import quantstats as qs
import yfinance as yf
import logging
from tqdm import tqdm

from src.data.dataset import STGNNDataset
from src.data.universe import UniverseManager
from src.models.stgnn import STGNN
from src.portfolio.constructor import QuintilePortfolioConstructor
from src.portfolio.backtester import Backtester
from src.portfolio.metrics import compute_all_metrics, format_metrics_table
from src.training.validation import PurgedWalkForwardCV
from src.utils.helpers import get_device, set_seed, GICS_SECTOR_MAP

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path="configs/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    set_seed(42)
    device = get_device()
    
    logger.info("Initializing Backtest Engine...")
    universe = UniverseManager()
    dataset = STGNNDataset(lookback_window=config['data']['lookback_window'])
    
    constructor = QuintilePortfolioConstructor(
        num_quantiles=config['portfolio'].get('num_quantiles', 5),
        gross_exposure=config['portfolio']['gross_exposure'],
        net_exposure_target=config['portfolio'].get('net_exposure_target', 0.0),
        sector_neutrality_limit=config['portfolio'].get('sector_neutrality_limit', 0.02),
        sector_map=GICS_SECTOR_MAP,
        max_position_weight=config['portfolio'].get('max_position_weight'),
    )
    
    # Initialize model
    model = STGNN.from_config(config).to(device)
    
    # Setup backtester
    backtester = Backtester(
        model=model,
        dataset=dataset,
        universe=universe,
        constructor=constructor,
        config=config,
        device=device
    )

    # Generate CV splits (matching scripts/train.py; backtest runs only on untouched test windows)
    valid_dates_set = set(dataset.dates[i] for i in dataset.valid_indices)
    valid_dates_index = pd.DatetimeIndex(
        sorted(d for d in dataset.dates if d in valid_dates_set)
    )
    
    cv = PurgedWalkForwardCV(
        start_date="2022-01-01", 
        end_date="2025-01-01", 
        n_splits=3,
        train_days=250,
        val_days=60,
        test_days=60,
        embargo_days=5
    )
    splits = cv.get_splits(valid_dates_index)
    
    # Run full backtest (also saves daily_rankings.parquet)
    returns_series, rankings_df = backtester.run_full_backtest(splits)
    
    if returns_series.empty:
        logger.error("No out-of-sample predictions generated.")
        return
    
    # Save returns
    returns_series.to_csv("data/processed/strategy_returns.csv")
    
    # Compute metrics against both benchmarks
    benchmarks = config.get('benchmarks', ['SPY', 'QQQ'])
    
    for benchmark_ticker in benchmarks:
        logger.info(f"\n{'='*50}\nMetrics vs {benchmark_ticker}\n{'='*50}")
        try:
            bench_data = yf.download(
                benchmark_ticker, 
                start=returns_series.index.min(), 
                end=returns_series.index.max(),
                progress=False
            )
            if isinstance(bench_data.columns, pd.MultiIndex):
                bench_data.columns = bench_data.columns.get_level_values(0)
            bench_returns = bench_data['Close'].pct_change().dropna()
            bench_returns.index = bench_returns.index.tz_localize(None)
            
            metrics = compute_all_metrics(returns_series, benchmark_returns=bench_returns)
            logger.info(f"\n{format_metrics_table(metrics)}")
        except Exception as e:
            logger.warning(f"Could not fetch {benchmark_ticker}: {e}")
            metrics = compute_all_metrics(returns_series)
            logger.info(f"\n{format_metrics_table(metrics)}")
    
    # Generate QuantStats HTML tearsheet
    logger.info("Generating QuantStats Tearsheet...")
    try:
        qs.reports.html(
            returns_series,
            benchmark='QQQ',
            title='ST-GNN StatArb Strategy',
            output='dashboard/tearsheet.html'
        )
    except Exception as e:
        logger.warning(f"Benchmark fetch failed ({e}). Generating without benchmark.")
        qs.reports.html(
            returns_series,
            title='ST-GNN StatArb Strategy',
            output='dashboard/tearsheet.html'
        )
    
    logger.info("Backtest complete! Open dashboard/tearsheet.html in your browser.")


if __name__ == "__main__":
    main()
