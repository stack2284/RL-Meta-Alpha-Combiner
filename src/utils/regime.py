# src/utils/regime.py
import logging
from datetime import datetime
from typing import Optional, Union

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

logger = logging.getLogger(__name__)


class RegimeDetector:
    """
    Causal 2-state Gaussian HMM regime detector.

    For each date t, the HMM is fitted only on past observations up to t
    (expanding window, refitted every `refit_every` trading days) and the
    state at t is decoded strictly from observations <= t.
    """

    def __init__(
        self,
        start_date: str = "2020-01-01",
        end_date: str = "2025-01-01",
        vol_window: int = 10,
        min_train_days: int = 60,
        refit_every: int = 20,
        random_state: int = 42,
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.vol_window = vol_window
        self.min_train_days = min_train_days
        self.refit_every = max(1, int(refit_every))
        self.random_state = random_state
        self.hmm_model = None
        self.regime_map = pd.Series(dtype=int)

    def _download_spy_data(self) -> pd.DataFrame:
        import yfinance as yf

        logger.info("Fetching SPY data for regime detection...")
        spy = yf.download(
            "SPY",
            start=self.start_date,
            end=self.end_date,
            progress=False,
        )
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = spy.columns.get_level_values(0)
        return spy

    def _prepare_features(
        self, prices: Union[pd.DataFrame, pd.Series]
    ) -> pd.DataFrame:
        if isinstance(prices, pd.Series):
            df = pd.DataFrame({"Close": prices})
        else:
            df = prices.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

        if "Close" not in df.columns:
            raise ValueError("Input prices DataFrame must contain a 'Close' column.")

        df = df.sort_index()
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df[~df.index.duplicated(keep="last")]

        df["Return"] = df["Close"].pct_change()
        df["Vol"] = df["Return"].rolling(self.vol_window).std()
        return df[["Return", "Vol"]].dropna()

    def _fit_hmm(self, X_train: np.ndarray):
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        X_scaled = (X_train - mean) / std

        model = GaussianHMM(
            n_components=2,
            covariance_type="full",
            n_iter=200,
            random_state=self.random_state,
        )
        model.fit(X_scaled)

        vol_means = model.means_[:, 1]
        if abs(vol_means[0] - vol_means[1]) > 1e-6:
            volatile_state_idx = int(np.argmax(vol_means))
        else:
            variances = [np.diag(cov).sum() for cov in model.covars_]
            volatile_state_idx = int(np.argmax(variances))

        return model, mean, std, volatile_state_idx

    def fit_predict(
        self, prices: Optional[Union[pd.DataFrame, pd.Series]] = None
    ) -> pd.Series:
        """
        Fits a causal expanding-window 2-state HMM and returns daily regimes
        (0 = calm, 1 = volatile). If `prices` is None, downloads SPY via yfinance.
        """
        if prices is None:
            prices = self._download_spy_data()

        feat_df = self._prepare_features(prices)
        if feat_df.empty:
            self.regime_map = pd.Series(dtype=int)
            return self.regime_map

        X = feat_df[["Return", "Vol"]].values
        n = len(X)
        regimes = np.zeros(n, dtype=int)

        current_model = None
        fit_mean = None
        fit_std = None
        volatile_state_idx = 1
        last_fit_idx = -self.refit_every

        logger.info(
            f"Running causal expanding-window Gaussian HMM over {n} days "
            f"(min_train_days={self.min_train_days}, refit_every={self.refit_every})..."
        )

        for i in range(n):
            if i + 1 < self.min_train_days:
                regimes[i] = 0
                continue

            if current_model is None or (i - last_fit_idx) >= self.refit_every:
                try:
                    current_model, fit_mean, fit_std, volatile_state_idx = self._fit_hmm(
                        X[: i + 1]
                    )
                    last_fit_idx = i
                except Exception as exc:
                    logger.warning(f"HMM fit failed at index {i}: {exc}")

            if current_model is None:
                regimes[i] = 0
                continue

            X_prefix_scaled = (X[: i + 1] - fit_mean) / fit_std
            try:
                state_t = int(current_model.predict(X_prefix_scaled)[-1])
                regimes[i] = 1 if state_t == volatile_state_idx else 0
            except Exception as exc:
                logger.warning(f"HMM decode failed at index {i}: {exc}")
                regimes[i] = regimes[i - 1] if i > 0 else 0

        self.hmm_model = current_model
        self.regime_map = pd.Series(regimes, index=feat_df.index, dtype=int)

        calm_pct = (regimes == 0).mean() * 100
        logger.info(
            f"Causal regime detection complete. "
            f"Calm days: {calm_pct:.1f}%, Volatile days: {100 - calm_pct:.1f}%"
        )
        return self.regime_map

    def get_regime(self, date: Union[datetime, pd.Timestamp]) -> int:
        """Returns 0 (calm) or 1 (volatile) for a given date using only past/current data."""
        if self.regime_map.empty:
            self.fit_predict()

        if self.regime_map.empty:
            return 0

        ts = pd.Timestamp(date)
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)

        if ts in self.regime_map.index:
            return int(self.regime_map.loc[ts])

        available_dates = self.regime_map.index[self.regime_map.index <= ts]
        if len(available_dates) == 0:
            return 0  # Default to calm if before our data
        return int(self.regime_map.loc[available_dates[-1]])
