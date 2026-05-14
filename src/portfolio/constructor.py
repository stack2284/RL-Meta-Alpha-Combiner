import pandas as pd 
import numpy as np 
import logging 

logger = logging.getLogger(__name__) 


class QuintilePortfolioConstructor: 
    """
    Converts raw ST-GNN scores into target portfolio weights using
    a long/short quintile strategy with optional sector-neutrality constraints.
    """
    def __init__(self,
                 num_quantiles=5, 
                 gross_exposure=2.0,
                 sector_neutrality_limit=0.02,
                 sector_map: dict = None):
        self.num_quantiles = num_quantiles 
        self.gross_exposure = gross_exposure
        self.sector_neutrality_limit = sector_neutrality_limit
        # sector_map: {ticker: "Technology", ...}
        self.sector_map = sector_map or {}

    def construct_weights(self, scores: np.ndarray, tickers: list) -> dict:
        """
        Convert raw ST-GNN scores into target portfolio weights.
        
        Args:
            scores: Array of predicted scores, one per stock.
            tickers: List of ticker symbols corresponding to scores.
        Returns:
            Dictionary of {ticker: weight} where sum(long weights) ≈ gross/2 
            and sum(short weights) ≈ -gross/2.
        """
        if len(scores) != len(tickers):
            raise ValueError(f"Score length ({len(scores)}) doesn't match ticker length ({len(tickers)})")
        
        score_series = pd.Series(scores, index=tickers)

        # Rank: 1 = highest predicted score, N = lowest
        ranks = score_series.rank(method='first', ascending=False)  
        total_valid = len(score_series)

        q_size = max(1, total_valid // self.num_quantiles)

        longs = ranks[ranks <= q_size].index.tolist()
        shorts = ranks[ranks > (total_valid - q_size)].index.tolist()

        long_weight_per_stock = (self.gross_exposure / 2.0) / len(longs) if len(longs) > 0 else 0.0 
        short_weight_per_stock = -(self.gross_exposure / 2.0) / len(shorts) if len(shorts) > 0 else 0.0 

        weights = {t: 0.0 for t in tickers}
        for t in longs:
            weights[t] = long_weight_per_stock 
        for t in shorts:
            weights[t] = short_weight_per_stock

        # Apply sector-neutrality constraint if sector_map is available
        if self.sector_map:
            weights = self._apply_sector_neutrality(weights)

        return weights
    
    def _apply_sector_neutrality(self, weights: dict) -> dict:
        """
        Adjust weights so that per-sector net exposure is within 
        ±sector_neutrality_limit of zero.
        """
        # Group weights by sector
        sector_exposure = {}
        sector_tickers = {}
        for ticker, w in weights.items():
            sector = self.sector_map.get(ticker, "Unknown")
            sector_exposure[sector] = sector_exposure.get(sector, 0.0) + w
            if sector not in sector_tickers:
                sector_tickers[sector] = []
            sector_tickers[sector].append(ticker)
        
        # Adjust sectors that exceed the limit
        for sector, net_exp in sector_exposure.items():
            if abs(net_exp) > self.sector_neutrality_limit:
                tickers_in_sector = sector_tickers[sector]
                excess = net_exp - np.sign(net_exp) * self.sector_neutrality_limit
                
                # Distribute the excess reduction proportionally among
                # the tickers contributing to the overweight direction
                if net_exp > 0:
                    # Overweight long — reduce long positions in this sector
                    contributors = [t for t in tickers_in_sector if weights[t] > 0]
                else:
                    # Overweight short — reduce short positions in this sector
                    contributors = [t for t in tickers_in_sector if weights[t] < 0]
                
                if contributors:
                    reduction_per = excess / len(contributors)
                    for t in contributors:
                        weights[t] -= reduction_per
        
        return weights 
    

