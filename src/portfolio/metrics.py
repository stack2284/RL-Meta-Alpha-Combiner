# src/portfolio/metrics.py
"""
Portfolio performance metrics for the ST-GNN statistical arbitrage strategy.
Computes all key quant metrics used in tearsheets and interview discussions.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict

logger = logging.getLogger(__name__)


def compute_all_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series = None,
    weights_history: pd.DataFrame = None,
    risk_free_rate: float = 0.0
) -> Dict[str, float]:
    """
    Compute comprehensive portfolio metrics.
    
    Args:
        returns: Daily portfolio returns (Series with DatetimeIndex).
        benchmark_returns: Daily benchmark returns (optional).
        weights_history: DataFrame of daily portfolio weights (optional, for turnover).
        risk_free_rate: Annualized risk-free rate (default 0).
    
    Returns:
        Dictionary of metric_name: value.
    """
    metrics = {}
    
    # --- Return Metrics ---
    metrics['total_return'] = (1 + returns).prod() - 1
    metrics['annualized_return'] = returns.mean() * 252
    metrics['annualized_volatility'] = returns.std() * np.sqrt(252)
    
    # --- Risk-Adjusted Metrics ---
    excess = returns.mean() - risk_free_rate / 252
    metrics['sharpe_ratio'] = (excess * 252) / (returns.std() * np.sqrt(252)) if returns.std() > 0 else 0.0
    
    downside = returns[returns < 0]
    if len(downside) > 1:
        downside_vol = downside.std() * np.sqrt(252)
        metrics['sortino_ratio'] = (returns.mean() * 252) / downside_vol if downside_vol > 0 else 0.0
    else:
        metrics['sortino_ratio'] = 0.0
    
    # --- Drawdown Metrics ---
    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.cummax()
    drawdown = (cum_returns - running_max) / running_max
    metrics['max_drawdown'] = drawdown.min()
    
    # Calmar ratio: annualized return / |max drawdown|
    metrics['calmar_ratio'] = (
        metrics['annualized_return'] / abs(metrics['max_drawdown']) 
        if metrics['max_drawdown'] != 0 else 0.0
    )
    
    # --- Drawdown Duration ---
    in_drawdown = drawdown < 0
    if in_drawdown.any():
        dd_groups = (~in_drawdown).cumsum()
        dd_durations = in_drawdown.groupby(dd_groups).sum()
        metrics['max_drawdown_duration_days'] = int(dd_durations.max())
    else:
        metrics['max_drawdown_duration_days'] = 0
    
    # --- Distribution Metrics ---
    metrics['skewness'] = returns.skew()
    metrics['kurtosis'] = returns.kurtosis()
    metrics['best_day'] = returns.max()
    metrics['worst_day'] = returns.min()
    metrics['pct_positive_days'] = (returns > 0).mean()
    
    # --- Turnover ---
    if weights_history is not None and len(weights_history) > 1:
        daily_turnover = weights_history.diff().abs().sum(axis=1)
        metrics['avg_daily_turnover'] = daily_turnover.mean()
        metrics['total_turnover'] = daily_turnover.sum()
    
    # --- Benchmark Comparison ---
    if benchmark_returns is not None:
        aligned = pd.concat([returns, benchmark_returns], axis=1, join='inner')
        aligned.columns = ['strategy', 'benchmark']
        aligned = aligned.dropna()
        
        if len(aligned) > 10:
            # Beta
            cov = np.cov(aligned['strategy'], aligned['benchmark'])
            metrics['beta'] = cov[0, 1] / cov[1, 1] if cov[1, 1] != 0 else 0.0
            
            # Alpha (annualized Jensen's alpha)
            metrics['alpha'] = (
                metrics['annualized_return'] - 
                metrics['beta'] * aligned['benchmark'].mean() * 252
            )
            
            # Correlation
            metrics['correlation_to_benchmark'] = aligned['strategy'].corr(aligned['benchmark'])
            
            # Information Ratio
            active_returns = aligned['strategy'] - aligned['benchmark']
            tracking_error = active_returns.std() * np.sqrt(252)
            metrics['information_ratio'] = (
                active_returns.mean() * 252 / tracking_error 
                if tracking_error > 0 else 0.0
            )
    
    return metrics


def compute_ic_summary(
    daily_ic: pd.Series,
) -> Dict[str, float]:
    """
    Compute Information Coefficient summary statistics.
    
    Args:
        daily_ic: Series of daily IC values.
    
    Returns:
        Dictionary with mean IC, IC std, ICIR, and % positive IC days.
    """
    return {
        'mean_ic': daily_ic.mean(),
        'ic_std': daily_ic.std(),
        'ic_ir': daily_ic.mean() / daily_ic.std() if daily_ic.std() > 0 else 0.0,
        'pct_positive_ic': (daily_ic > 0).mean(),
    }


def format_metrics_table(metrics: Dict[str, float]) -> str:
    """Format metrics dictionary as a readable string table."""
    lines = []
    lines.append(f"{'Metric':<35} {'Value':>12}")
    lines.append("-" * 48)
    
    formatters = {
        'total_return': lambda v: f"{v*100:.2f}%",
        'annualized_return': lambda v: f"{v*100:.2f}%",
        'annualized_volatility': lambda v: f"{v*100:.2f}%",
        'max_drawdown': lambda v: f"{v*100:.2f}%",
        'best_day': lambda v: f"{v*100:.2f}%",
        'worst_day': lambda v: f"{v*100:.2f}%",
        'pct_positive_days': lambda v: f"{v*100:.1f}%",
        'avg_daily_turnover': lambda v: f"{v*100:.2f}%",
    }
    
    for key, value in metrics.items():
        formatter = formatters.get(key, lambda v: f"{v:.4f}")
        lines.append(f"{key:<35} {formatter(value):>12}")
    
    return "\n".join(lines)
