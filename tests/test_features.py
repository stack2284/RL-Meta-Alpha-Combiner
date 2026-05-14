# tests/test_features.py
"""Tests for feature engineering pipeline."""

import pytest
import pandas as pd
import numpy as np
from src.data.features import compute_features, cross_sectional_zscore


@pytest.fixture
def sample_ohlcv():
    """Create synthetic OHLCV data for one stock."""
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=100, freq='B')
    prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
    volume = np.random.randint(1_000_000, 10_000_000, size=100)
    
    df = pd.DataFrame({
        'Open': prices + np.random.randn(100) * 0.1,
        'High': prices + abs(np.random.randn(100)) * 0.5,
        'Low': prices - abs(np.random.randn(100)) * 0.5,
        'Close': prices,
        'Volume': volume,
    }, index=dates)
    df.index.name = 'Date'
    return df


@pytest.fixture
def multi_stock_features():
    """Create synthetic multi-stock feature DataFrame for z-score testing."""
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=50, freq='B')
    tickers = ['AAPL', 'MSFT', 'NVDA', 'AMZN']
    
    records = []
    for ticker in tickers:
        for date in dates:
            records.append({
                'Date': date,
                'Ticker': ticker,
                'ret_1d': np.random.randn() * 0.02,
                'ret_5d': np.random.randn() * 0.05,
                'ret_20d': np.random.randn() * 0.10,
                'vol_10d': abs(np.random.randn()) * 0.02,
                'vol_20d': abs(np.random.randn()) * 0.03,
                'log_volume': np.random.randn() + 15,
                'log_dollar_volume': np.random.randn() + 20,
            })
    
    df = pd.DataFrame(records).set_index(['Date', 'Ticker'])
    return df


class TestComputeFeatures:
    def test_returns_computed(self, sample_ohlcv):
        result = compute_features(sample_ohlcv)
        assert 'ret_1d' in result.columns
        assert 'ret_5d' in result.columns
        assert 'ret_20d' in result.columns
    
    def test_volatility_computed(self, sample_ohlcv):
        result = compute_features(sample_ohlcv)
        assert 'vol_10d' in result.columns
        assert 'vol_20d' in result.columns
        # Volatility should be positive
        assert (result['vol_10d'] >= 0).all()
        assert (result['vol_20d'] >= 0).all()
    
    def test_volume_features(self, sample_ohlcv):
        result = compute_features(sample_ohlcv)
        assert 'log_volume' in result.columns
        assert 'log_dollar_volume' in result.columns
        # Log of positive numbers should be finite
        assert result['log_volume'].isna().sum() == 0
    
    def test_target_created(self, sample_ohlcv):
        result = compute_features(sample_ohlcv)
        assert 'target_ret_1d' in result.columns
    
    def test_no_nans_in_output(self, sample_ohlcv):
        result = compute_features(sample_ohlcv)
        feature_cols = ['ret_1d', 'ret_5d', 'ret_20d', 'vol_10d', 'vol_20d',
                        'log_volume', 'log_dollar_volume']
        for col in feature_cols:
            assert result[col].isna().sum() == 0, f"NaNs found in {col}"


class TestCrossSectionalZscore:
    def test_zscore_mean_near_zero(self, multi_stock_features):
        feature_cols = ['ret_1d', 'ret_5d', 'ret_20d']
        result = cross_sectional_zscore(multi_stock_features.copy(), feature_cols)
        
        # Per-day mean should be approximately 0
        for col in feature_cols:
            daily_means = result[col].groupby(level='Date').mean()
            assert abs(daily_means.mean()) < 0.1, f"{col} cross-sectional mean not near 0"
    
    def test_zscore_std_near_one(self, multi_stock_features):
        feature_cols = ['ret_1d']
        result = cross_sectional_zscore(multi_stock_features.copy(), feature_cols)
        
        # Per-day std should be approximately 1
        daily_stds = result['ret_1d'].groupby(level='Date').std()
        assert abs(daily_stds.mean() - 1.0) < 0.3, "Cross-sectional std not near 1"
    
    def test_shape_preserved(self, multi_stock_features):
        feature_cols = ['ret_1d', 'ret_5d']
        original_shape = multi_stock_features.shape
        result = cross_sectional_zscore(multi_stock_features.copy(), feature_cols)
        assert result.shape == original_shape
