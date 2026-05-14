# src/utils/regime.py
import yfinance as yf
import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class RegimeDetector:
    def __init__(self, start_date="2020-01-01", end_date="2025-01-01"):
        self.start_date = start_date
        self.end_date = end_date
        self.hmm_model = None
        self.regime_map = pd.Series(dtype=int)
        
    def fit_predict(self) -> pd.Series:
        """Fetches SPY data, fits HMM, and returns daily regimes."""
        logger.info(f"Fetching SPY data for regime detection...")
        spy = yf.download('SPY', start=self.start_date, end=self.end_date, progress=False)
        
        # Flatten multi-index if necessary
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = spy.columns.get_level_values(0)
            
        spy['Return'] = spy['Close'].pct_change()
        spy = spy.dropna()
        
        # We use returns and volatility to detect the regime
        spy['Vol'] = spy['Return'].rolling(10).std()
        spy = spy.dropna()
        
        X = spy[['Return', 'Vol']].values
        
        logger.info("Fitting Gaussian HMM (2 states)...")
        # Fix the random state for reproducibility
        self.hmm_model = GaussianHMM(n_components=2, covariance_type="full", n_iter=1000, random_state=42)
        self.hmm_model.fit(X)
        
        states = self.hmm_model.predict(X)
        
        # We need to identify which state is "Volatile" (state 1) and which is "Calm" (state 0)
        # The state with higher variance is the volatile regime
        variances = [np.diag(cov).sum() for cov in self.hmm_model.covars_]
        volatile_state_idx = np.argmax(variances)
        
        # Map to 0 (Calm) and 1 (Volatile)
        mapped_states = np.where(states == volatile_state_idx, 1, 0)
        
        self.regime_map = pd.Series(mapped_states, index=spy.index)
        
        calm_pct = (mapped_states == 0).mean() * 100
        logger.info(f"Regime detection complete. Calm days: {calm_pct:.1f}%, Volatile days: {100-calm_pct:.1f}%")
        
        return self.regime_map

    def get_regime(self, date: datetime) -> int:
        """Returns 0 (calm) or 1 (volatile) for a given date."""
        if self.regime_map.empty:
            self.fit_predict()
            
        # If exact date not found, get the closest previous date
        if date not in self.regime_map.index:
            available_dates = self.regime_map.index[self.regime_map.index <= date]
            if len(available_dates) == 0:
                return 0 # Default to calm if before our data
            date = available_dates[-1]
            
        return self.regime_map.loc[date]