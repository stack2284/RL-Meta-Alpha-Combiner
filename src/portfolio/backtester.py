# src/portfolio/backtester.py
"""
Walk-forward out-of-sample backtester for the ST-GNN strategy.
Extracted from scripts/backtest.py into a reusable, testable class.
"""

import torch
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Optional

from src.data.dataset import STGNNDataset
from src.data.universe import UniverseManager
from src.portfolio.constructor import QuintilePortfolioConstructor
from src.portfolio.metrics import compute_all_metrics, format_metrics_table

logger = logging.getLogger(__name__)


class Backtester:
    """
    Out-of-sample backtester for the ST-GNN long/short strategy.
    
    Handles:
      - Walking through OOS periods day by day
      - Computing portfolio P&L with transaction costs and borrow costs
      - Tracking turnover, exposure, and per-day weights
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        dataset: STGNNDataset,
        universe: UniverseManager,
        constructor: QuintilePortfolioConstructor,
        config: dict,
        device: torch.device = torch.device('cpu')
    ):
        self.model = model.to(device)
        self.model.eval()
        self.dataset = dataset
        self.universe = universe
        self.constructor = constructor
        self.device = device
        
        # Cost parameters
        self.tc_bps = config['portfolio']['transaction_cost_bps'] / 10000.0
        self.borrow_cost_daily = config['portfolio']['short_borrow_cost_annual'] / 252.0
        
        # Load actual returns
        self.actual_returns = pd.read_parquet(
            "data/processed/features.parquet", 
            columns=['target_ret_1d']
        )
        
    def run_oos_period(
        self,
        oos_start: str,
        oos_end: str,
        model_path: Optional[str] = None
    ) -> Dict:
        """
        Run backtest over a single OOS period.
        
        Args:
            oos_start: Start date string (YYYY-MM-DD).
            oos_end: End date string (YYYY-MM-DD).
            model_path: Path to model checkpoint to load (optional).
            
        Returns:
            Dictionary with 'returns', 'dates', 'weights_history', 'turnover_history'.
        """
        if model_path and Path(model_path).exists():
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=True)
            )
            self.model.eval()
        
        # Find dataset indices in the OOS window
        oos_indices = [
            i for i in self.dataset.valid_indices 
            if pd.Timestamp(oos_start) <= self.dataset.dates[i] <= pd.Timestamp(oos_end)
        ]
        
        portfolio_returns = []
        portfolio_dates = []
        weights_history = []
        turnover_history = []
        scores_history = []
        previous_weights = None
        
        for idx in tqdm(oos_indices, desc=f"Backtesting {oos_start} → {oos_end}", leave=False):
            # Get the dataset item by finding its position in valid_indices
            try:
                dataset_idx = self.dataset.valid_indices.index(idx)
            except ValueError:
                continue
                
            item = self.dataset[dataset_idx]
            date = item['date']
            
            # Run model inference
            x_w = item['x_window'].unsqueeze(0).to(self.device)
            e_idx = [item['edge_index'].to(self.device)]
            e_typ = [item['edge_type'].to(self.device)]
            
            with torch.no_grad():
                scores = self.model(x_w, e_idx, e_typ).squeeze(0).cpu().numpy()
            
            # Construct portfolio weights
            tickers = [self.universe.get_ticker(i) for i in range(self.universe.get_num_nodes())]
            target_weights = self.constructor.construct_weights(scores, tickers)
            
            # Track raw scores for rankings export
            scores_history.append(dict(zip(tickers, scores.tolist())))
            
            # Fetch actual returns for this day
            try:
                day_returns = self.actual_returns.xs(pd.Timestamp(date), level='Date')
            except KeyError:
                continue
            
            # Calculate daily P&L
            daily_pnl = 0.0
            turnover = 0.0
            
            for ticker in tickers:
                w = target_weights[ticker]
                
                # Get actual return
                try:
                    ret = day_returns.at[ticker, 'target_ret_1d']
                    if np.isnan(ret):
                        ret = 0.0
                except KeyError:
                    ret = 0.0
                
                # P&L from position
                daily_pnl += w * ret
                
                # Short borrow cost
                if w < 0:
                    daily_pnl -= abs(w) * self.borrow_cost_daily
                
                # Transaction cost from turnover
                if previous_weights is not None:
                    trade_size = abs(w - previous_weights.get(ticker, 0.0))
                    turnover += trade_size
                    daily_pnl -= trade_size * self.tc_bps
                else:
                    # Initial portfolio setup cost
                    daily_pnl -= abs(w) * self.tc_bps
            
            previous_weights = target_weights
            portfolio_returns.append(daily_pnl)
            portfolio_dates.append(date)
            weights_history.append(target_weights)
            turnover_history.append(turnover)
        
        return {
            'returns': portfolio_returns,
            'dates': portfolio_dates,
            'weights_history': weights_history,
            'turnover_history': turnover_history,
            'scores_history': scores_history,
        }
    
    def run_full_backtest(
        self,
        splits: List[tuple],
    ) -> tuple:
        """
        Run backtest across all walk-forward splits.
        
        Args:
            splits: List of (train_start, train_end, val_start, val_end) tuples.
            
        Returns:
            Tuple of (returns_series, rankings_df).
        """
        all_returns = []
        all_dates = []
        all_scores = []
        all_score_dates = []
        
        for fold_idx, (_, _, v_start, v_end) in enumerate(splits):
            model_path = f"data/processed/models/best_model_fold_{fold_idx}.pt"
            
            if not Path(model_path).exists():
                logger.warning(f"Model checkpoint {model_path} missing. Skipping fold {fold_idx}.")
                continue
            
            logger.info(f"Running OOS Backtest for Fold {fold_idx} ({v_start} to {v_end})")
            result = self.run_oos_period(v_start, v_end, model_path=model_path)
            
            all_returns.extend(result['returns'])
            all_dates.extend(result['dates'])
            all_scores.extend(result['scores_history'])
            all_score_dates.extend(result['dates'])
        
        if not all_returns:
            logger.error("No out-of-sample predictions generated across any fold.")
            return pd.Series(dtype=float), pd.DataFrame()
        
        # Build returns series and handle overlapping fold boundaries
        returns_series = pd.Series(all_returns, index=pd.DatetimeIndex(all_dates))
        returns_series.index = returns_series.index.tz_localize(None)
        returns_series = returns_series.groupby(level=0).mean().sort_index()
        
        # Build rankings DataFrame: rows = dates, columns = tickers, values = raw scores
        rankings_df = pd.DataFrame(all_scores, index=pd.DatetimeIndex(all_score_dates))
        rankings_df.index = rankings_df.index.tz_localize(None)
        rankings_df.index.name = 'Date'
        # Handle overlapping fold boundaries: keep most recent fold's predictions
        rankings_df = rankings_df[~rankings_df.index.duplicated(keep='last')]
        rankings_df = rankings_df.sort_index()
        
        # Save rankings to disk for dashboard consumption
        rankings_path = Path("data/processed/daily_rankings.parquet")
        rankings_path.parent.mkdir(parents=True, exist_ok=True)
        rankings_df.to_parquet(rankings_path)
        logger.info(f"Saved daily rankings ({len(rankings_df)} days × {len(rankings_df.columns)} stocks) "
                     f"→ {rankings_path}")
        
        # Log summary metrics
        metrics = compute_all_metrics(returns_series)
        logger.info(f"\n{'='*50}\nBacktest Summary\n{'='*50}")
        logger.info(f"\n{format_metrics_table(metrics)}")
        
        return returns_series, rankings_df

