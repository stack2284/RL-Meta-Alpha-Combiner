# tests/test_regime.py
"""Offline tests for causal expanding-window RegimeDetector."""

import numpy as np
import pandas as pd
import pytest

from src.utils.regime import RegimeDetector


def _make_synthetic_prices(
    n_calm: int = 80,
    n_volatile: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    calm_rets = rng.normal(0.0003, 0.003, size=n_calm)
    vol_rets = rng.normal(-0.0005, 0.045, size=n_volatile)
    rets = np.concatenate([calm_rets, vol_rets])
    prices = 100.0 * np.cumprod(1.0 + rets)
    dates = pd.date_range("2022-01-03", periods=len(prices), freq="B")
    return pd.DataFrame({"Close": prices}, index=dates)


class TestCausalRegimeDetector:
    def test_changing_future_rows_does_not_change_past_regimes(self):
        """Strict causality: mutating future prices must leave all past regimes identical."""
        prices_base = _make_synthetic_prices(n_calm=70, n_volatile=70, seed=7)
        t_cut = prices_base.index[85]

        prices_perturbed = prices_base.copy()
        future_mask = prices_perturbed.index > t_cut
        # Inject extreme alternating crash/rally shocks strictly after t_cut
        n_future = int(future_mask.sum())
        shocks = np.where(np.arange(n_future) % 2 == 0, 1.30, 0.72)
        prices_perturbed.loc[future_mask, "Close"] = (
            prices_base.loc[t_cut, "Close"] * np.cumprod(shocks)
        )

        det_base = RegimeDetector(
            vol_window=10, min_train_days=30, refit_every=10, random_state=42
        )
        det_perturbed = RegimeDetector(
            vol_window=10, min_train_days=30, refit_every=10, random_state=42
        )

        regimes_base = det_base.fit_predict(prices=prices_base)
        regimes_perturbed = det_perturbed.fit_predict(prices=prices_perturbed)

        past_base = regimes_base.loc[:t_cut]
        past_perturbed = regimes_perturbed.loc[:t_cut]

        # Ensure HMM was actually fitted multiple times before t_cut
        assert len(past_base) > 50
        assert past_base.equals(past_perturbed)

    def test_detects_calm_and_volatile_regimes(self):
        rng = np.random.default_rng(42)
        calm_rets = rng.normal(0.0002, 0.002, size=60)
        vol_rets = rng.normal(-0.0005, 0.05, size=60)
        rets = np.concatenate([calm_rets, vol_rets])
        prices = pd.DataFrame(
            {"Close": 100.0 * np.cumprod(1.0 + rets)},
            index=pd.date_range("2022-01-03", periods=len(rets), freq="B"),
        )
        det = RegimeDetector(
            vol_window=10, min_train_days=30, refit_every=10, random_state=42
        )
        regimes = det.fit_predict(prices=prices)

        assert set(regimes.unique()).issubset({0, 1})
        assert (regimes == 0).any()
        assert (regimes == 1).any()
        # Later high-volatility stretch should have more volatile days than early calm stretch
        early_vol_rate = regimes.iloc[:50].mean()
        late_vol_rate = regimes.iloc[70:].mean()
        assert late_vol_rate > early_vol_rate

    def test_get_regime_never_looks_ahead_on_non_trading_dates(self):
        prices = _make_synthetic_prices(n_calm=50, n_volatile=50, seed=11)
        det = RegimeDetector(
            vol_window=10, min_train_days=30, refit_every=10, random_state=42
        )
        regimes = det.fit_predict(prices=prices)

        # Before available history defaults to calm (0)
        early_date = regimes.index[0] - pd.Timedelta(days=5)
        assert det.get_regime(early_date) == 0

        # Find a Friday in the index and verify Saturday resolves to Friday, not Monday
        fridays = [d for d in regimes.index if d.weekday() == 4]
        assert fridays
        friday = fridays[-1]
        saturday = friday + pd.Timedelta(days=1)
        assert det.get_regime(saturday) == int(regimes.loc[friday])

    def test_offline_fit_predict_never_uses_network(self, monkeypatch):
        prices = _make_synthetic_prices(n_calm=45, n_volatile=20, seed=3)
        det = RegimeDetector(vol_window=10, min_train_days=30, refit_every=15)

        def _forbid_network(self):
            raise AssertionError("Network download should not be called when prices are passed")

        monkeypatch.setattr(RegimeDetector, "_download_spy_data", _forbid_network)
        regimes = det.fit_predict(prices=prices)
        assert len(regimes) > 0
