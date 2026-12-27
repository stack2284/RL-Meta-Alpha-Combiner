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
        device: torch.device = torch.device('cpu'),
        features_path: Optional[str] = None,
        models_dir: str = "data/processed/models",
        rankings_path: Optional[str] = "data/processed/daily_rankings.parquet",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.dataset = dataset
        self.universe = universe
        self.constructor = constructor
        self.device = device
        self.models_dir = Path(models_dir)
        self.rankings_path = Path(rankings_path) if rankings_path is not None else None

        # Cost parameters
        self.tc_bps = config['portfolio']['transaction_cost_bps'] / 10000.0
        self.borrow_cost_daily = config['portfolio']['short_borrow_cost_annual'] / 252.0

        # Load actual returns from the dataset's feature file by default
        actual_features_path = (
            features_path
            if features_path is not None
            else getattr(dataset, "feature_path", "data/processed/features.parquet")
        )
        self.actual_returns = pd.read_parquet(
            actual_features_path,
            columns=['target_ret_1d'],
        )

    def _resolve_tickers(self) -> List[str]:
        """Align model output indices directly with the dataset's ticker ordering."""
        dataset_tickers = getattr(self.dataset, "tickers", None)
        if dataset_tickers:
            return list(dataset_tickers)
        return [self.universe.get_ticker(i) for i in range(self.universe.get_num_nodes())]

    def run_oos_period(
        self,
        oos_start: str,
        oos_end: str,
        model_path: Optional[str] = None,
        initial_weights: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Run backtest over a single untouched OOS test period.

        Args:
            oos_start: Start date string (YYYY-MM-DD).
            oos_end: End date string (YYYY-MM-DD).
            model_path: Path to model checkpoint to load (optional).
            initial_weights: Portfolio weights carried over from the prior period (optional).

        Returns:
            Dictionary with 'returns', 'dates', 'weights_history',
            'turnover_history', 'scores_history', and 'last_weights'.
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
        idx_to_pos = {val_idx: pos for pos, val_idx in enumerate(self.dataset.valid_indices)}
        tickers = self._resolve_tickers()

        portfolio_returns = []
        portfolio_dates = []
        weights_history = []
        turnover_history = []
        scores_history = []
        previous_weights = dict(initial_weights) if initial_weights is not None else None

        for idx in tqdm(oos_indices, desc=f"Backtesting {oos_start} → {oos_end}", leave=False):
            dataset_idx = idx_to_pos.get(idx)
            if dataset_idx is None:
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
            target_weights = self.constructor.construct_weights(scores, tickers)

            # Fetch actual returns for this day
            try:
                day_returns = self.actual_returns.xs(pd.Timestamp(date), level='Date')
            except KeyError:
                continue

            # Track raw scores for rankings export
            scores_history.append(dict(zip(tickers, scores.tolist())))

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
                else:
                    trade_size = abs(w)
                turnover += trade_size
                daily_pnl -= trade_size * self.tc_bps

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
            'last_weights': previous_weights,
        }

    def run_full_backtest(
        self,
        splits: List[tuple],
    ) -> tuple:
        """
        Run backtest across all walk-forward splits using ONLY the untouched
        test windows (never the early-stopping validation windows).

        Args:
            splits: List of 6-tuples
                (train_start, train_end, val_start, val_end, test_start, test_end).

        Returns:
            Tuple of (returns_series, rankings_df).
        """
        all_returns = []
        all_dates = []
        all_scores = []
        all_score_dates = []
        carry_weights = None

        for fold_idx, split in enumerate(splits):
            if len(split) != 6:
                raise ValueError(
                    "Each split must be a 6-tuple "
                    "(train_start, train_end, val_start, val_end, test_start, test_end); "
                    "validation windows must not be reused as OOS test windows."
                )

            _, _, _, _, test_start, test_end = split
            model_path = self.models_dir / f"best_model_fold_{fold_idx}.pt"

            if not model_path.exists():
                logger.warning(f"Model checkpoint {model_path} missing. Skipping fold {fold_idx}.")
                continue

            logger.info(
                f"Running untouched OOS Test Backtest for Fold {fold_idx} "
                f"({test_start} to {test_end})"
            )
            result = self.run_oos_period(
                test_start,
                test_end,
                model_path=str(model_path),
                initial_weights=carry_weights,
            )

            if result['last_weights'] is not None:
                carry_weights = result['last_weights']

            all_returns.extend(result['returns'])
            all_dates.extend(result['dates'])
            all_scores.extend(result['scores_history'])
            all_score_dates.extend(result['dates'])

        if not all_returns:
            logger.error("No out-of-sample predictions generated across any fold.")
            return pd.Series(dtype=float), pd.DataFrame()

        # Build returns series and handle any overlapping fold boundaries
        returns_series = pd.Series(all_returns, index=pd.DatetimeIndex(all_dates))
        returns_series.index = returns_series.index.tz_localize(None)
        returns_series = returns_series.groupby(level=0).mean().sort_index()

        # Build rankings DataFrame: rows = dates, columns = tickers, values = raw scores
        rankings_df = pd.DataFrame(all_scores, index=pd.DatetimeIndex(all_score_dates))
        rankings_df.index = rankings_df.index.tz_localize(None)
        rankings_df.index.name = 'Date'
        rankings_df = rankings_df[~rankings_df.index.duplicated(keep='last')]
        rankings_df = rankings_df.sort_index()

        # Save rankings to disk for dashboard consumption
        if self.rankings_path is not None:
            self.rankings_path.parent.mkdir(parents=True, exist_ok=True)
            rankings_df.to_parquet(self.rankings_path)
            logger.info(
                f"Saved daily rankings ({len(rankings_df)} days × {len(rankings_df.columns)} stocks) "
                f"→ {self.rankings_path}"
            )

        # Log summary metrics
        metrics = compute_all_metrics(returns_series)
        logger.info(f"\n{'='*50}\nBacktest Summary\n{'='*50}")
        logger.info(f"\n{format_metrics_table(metrics)}")

        return returns_series, rankings_df

