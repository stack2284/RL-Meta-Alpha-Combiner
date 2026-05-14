# tests/test_portfolio.py
"""Tests for portfolio construction and metrics."""
import pytest
import numpy as np
import pandas as pd
from src.portfolio.constructor import QuintilePortfolioConstructor
from src.portfolio.metrics import compute_all_metrics

class TestQuintilePortfolioConstructor:
    def test_net_exposure_near_zero(self):
        c = QuintilePortfolioConstructor(num_quantiles=5, gross_exposure=2.0)
        scores = np.random.randn(100)
        tickers = [f"T{i}" for i in range(100)]
        weights = c.construct_weights(scores, tickers)
        net = sum(weights.values())
        assert abs(net) < 0.01, f"Net exposure {net} not near zero"

    def test_correct_number_of_positions(self):
        c = QuintilePortfolioConstructor(num_quantiles=5, gross_exposure=2.0)
        scores = np.random.randn(100)
        tickers = [f"T{i}" for i in range(100)]
        weights = c.construct_weights(scores, tickers)
        longs = sum(1 for w in weights.values() if w > 0)
        shorts = sum(1 for w in weights.values() if w < 0)
        assert longs == 20
        assert shorts == 20

    def test_gross_exposure(self):
        c = QuintilePortfolioConstructor(num_quantiles=5, gross_exposure=2.0)
        scores = np.random.randn(50)
        tickers = [f"T{i}" for i in range(50)]
        weights = c.construct_weights(scores, tickers)
        gross = sum(abs(w) for w in weights.values())
        assert abs(gross - 2.0) < 0.01

    def test_length_mismatch_raises(self):
        c = QuintilePortfolioConstructor()
        with pytest.raises(ValueError):
            c.construct_weights(np.array([1, 2, 3]), ["A", "B"])

    def test_no_variable_shadowing(self):
        """Regression test for the tickers variable shadowing bug."""
        c = QuintilePortfolioConstructor(num_quantiles=5, gross_exposure=2.0)
        tickers = [f"STOCK_{i}" for i in range(20)]
        scores = np.arange(20, dtype=float)
        weights = c.construct_weights(scores, tickers)
        assert set(weights.keys()) == set(tickers)
        assert all(isinstance(k, str) for k in weights.keys())

    def test_sector_neutrality(self):
        sector_map = {f"T{i}": "Tech" if i < 50 else "Health" for i in range(100)}
        c = QuintilePortfolioConstructor(
            num_quantiles=5, gross_exposure=2.0,
            sector_neutrality_limit=0.02, sector_map=sector_map
        )
        scores = np.random.randn(100)
        tickers = [f"T{i}" for i in range(100)]
        weights = c.construct_weights(scores, tickers)
        # Check per-sector net exposure
        for sector in ["Tech", "Health"]:
            sector_tickers = [t for t, s in sector_map.items() if s == sector]
            net = sum(weights[t] for t in sector_tickers)
            assert abs(net) <= 0.025  # Allow small tolerance

class TestMetrics:
    def test_sharpe_positive_for_good_returns(self):
        np.random.seed(42)
        rets = pd.Series(np.random.randn(252) * 0.01 + 0.001,
                         index=pd.date_range('2023-01-01', periods=252, freq='B'))
        metrics = compute_all_metrics(rets)
        assert metrics['sharpe_ratio'] > 0

    def test_max_drawdown_negative(self):
        rets = pd.Series([-0.01] * 10,
                         index=pd.date_range('2023-01-01', periods=10, freq='B'))
        metrics = compute_all_metrics(rets)
        assert metrics['max_drawdown'] < 0

    def test_pct_positive_days(self):
        rets = pd.Series([0.01, -0.01, 0.01, 0.01, -0.01],
                         index=pd.date_range('2023-01-01', periods=5, freq='B'))
        metrics = compute_all_metrics(rets)
        assert metrics['pct_positive_days'] == pytest.approx(0.6)

    def test_beta_with_benchmark(self):
        np.random.seed(42)
        idx = pd.date_range('2023-01-01', periods=100, freq='B')
        bench = pd.Series(np.random.randn(100) * 0.01, index=idx)
        strat = bench * 0.5 + np.random.randn(100) * 0.005  # Beta ≈ 0.5
        strat = pd.Series(strat, index=idx)
        metrics = compute_all_metrics(strat, benchmark_returns=bench)
        assert 0.2 < metrics['beta'] < 0.8
