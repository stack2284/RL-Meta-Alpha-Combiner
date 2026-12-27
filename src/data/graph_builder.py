# src/data/graph_builder.py
"""
Multi-relational graph construction for ST-GNN.

Builds 3 edge types per trading day:
  Type 0: Fundamental (Sector) edges — static, GICS sector pairs
  Type 1: Supply Chain edges — semi-static, from curated CSV
  Type 2: Correlation edges — dynamic, regime-aware threshold
"""

import pandas as pd
import numpy as np
import torch
import logging
import os
from pathlib import Path
from tqdm import tqdm
from src.data.universe import UniverseManager
from src.utils.regime import RegimeDetector
from src.utils.helpers import GICS_SECTOR_MAP

logger = logging.getLogger(__name__)


class GraphBuilder:
    def __init__(self, 
                 features_path="data/processed/features.parquet",
                 supply_chain_path="data/supply_chain.csv",
                 lookback_window=30,
                 regime_thresholds=None,
                 universe=None,
                 regime_detector=None,
                 raw_data_path="data/raw/nasdaq100_ohlcv.parquet"):
        
        self.features_df = pd.read_parquet(features_path)
        if Path(supply_chain_path).exists() and os.path.getsize(supply_chain_path) > 0:
            try:
                self.supply_chain_df = pd.read_csv(supply_chain_path)
            except pd.errors.EmptyDataError:
                self.supply_chain_df = pd.DataFrame()
        else:
            self.supply_chain_df = pd.DataFrame()
        self.lookback_window = lookback_window
        
        # Regime-aware correlation thresholds
        self.regime_thresholds = regime_thresholds or {'calm': 0.80, 'volatile': 0.60}
        
        if universe is not None:
            self.universe = universe
        else:
            feature_tickers = self.features_df.index.get_level_values('Ticker').unique().tolist()
            self.universe = UniverseManager(tickers=feature_tickers)

        if regime_detector is not None:
            self.regime_detector = regime_detector
            if self.regime_detector.regime_map.empty:
                self.regime_detector.fit_predict()
        else:
            self.regime_detector = RegimeDetector()
            self.regime_detector.fit_predict()
        
        # Precompute static edges
        self._sector_edges = self._build_sector_edges()
        self._supply_chain_edges = self._build_supply_chain_edges()
        
        # Returns matrix for rolling correlations
        self.raw_returns = self._extract_returns_matrix()
        
        logger.info(f"Graph Builder initialized: {len(self._sector_edges)} sector edges, "
                     f"{len(self._supply_chain_edges)} supply chain edges")
        
    def _extract_returns_matrix(self) -> pd.DataFrame:
        """Creates a Date x Ticker matrix of raw (non-z-scored) daily returns."""
        if 'raw_ret_1d' in self.features_df.columns:
            returns_matrix = self.features_df['raw_ret_1d'].unstack(level='Ticker')
        elif 'Close' in self.features_df.columns:
            closes = self.features_df['Close'].unstack(level='Ticker').sort_index()
            returns_matrix = closes.pct_change()
        else:
            returns_matrix = self.features_df['ret_1d'].unstack(level='Ticker')
        return returns_matrix.sort_index().reindex(columns=self.universe.tickers)

    def _build_sector_edges(self) -> list:
        """
        Build static fundamental edges (Type 0).
        Two stocks are connected if they share the same GICS sector.
        """
        edges = []
        # Group tickers by sector
        sector_groups = {}
        for ticker in self.universe.tickers:
            sector = GICS_SECTOR_MAP.get(ticker, "Unknown")
            if sector not in sector_groups:
                sector_groups[sector] = []
            sector_groups[sector].append(ticker)
        
        # Connect all pairs within each sector
        for sector, tickers in sector_groups.items():
            if sector == "Unknown":
                continue
            for i in range(len(tickers)):
                for j in range(i + 1, len(tickers)):
                    u = self.universe.get_index(tickers[i])
                    v = self.universe.get_index(tickers[j])
                    if u != -1 and v != -1:
                        edges.append((u, v))
                        edges.append((v, u))  # Bidirectional
        
        logger.info(f"Built {len(edges)} sector edges across "
                     f"{len(sector_groups)} GICS sectors")
        return list(set(edges))

    def _build_supply_chain_edges(self) -> list:
        """Build static supply chain edges (Type 1)."""
        edges = []
        if self.supply_chain_df.empty:
            return edges
            
        for _, row in self.supply_chain_df.iterrows():
            u = self.universe.get_index(row['supplier_ticker'])
            v = self.universe.get_index(row['customer_ticker'])
            if u != -1 and v != -1:
                edges.append((u, v))
                edges.append((v, u))  # Bidirectional
        return list(set(edges))

    def build_daily_graph(self, date) -> dict:
        """Builds multi-relational edges for a specific date."""
        edges_u, edges_v, edge_types, edge_weights = [], [], [], []
        
        # 1. Fundamental/Sector Edges (Type 0) — Static
        for u, v in self._sector_edges:
            edges_u.append(u)
            edges_v.append(v)
            edge_types.append(0)
            edge_weights.append(1.0)
        
        # 2. Supply Chain Edges (Type 1) — Semi-static
        for u, v in self._supply_chain_edges:
            edges_u.append(u)
            edges_v.append(v)
            edge_types.append(1)
            edge_weights.append(1.0)
            
        # 3. Correlation Edges (Type 2) — Dynamic, regime-aware
        regime = self.regime_detector.get_regime(date)
        threshold = (self.regime_thresholds['volatile'] if regime == 1 
                     else self.regime_thresholds['calm'])
        
        # Get historical returns window for correlation
        try:
            end_loc = self.raw_returns.index.get_loc(date)
        except KeyError:
            end_loc = -1
            
        if end_loc >= self.lookback_window:
            window_returns = self.raw_returns.iloc[end_loc - self.lookback_window : end_loc]
            corr_matrix = window_returns.corr().values
            num_nodes = len(self.universe.tickers)
            
            # Extract upper triangle indices where |correlation| > threshold
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    if not np.isnan(corr_matrix[i, j]) and abs(corr_matrix[i, j]) > threshold:
                        edges_u.extend([i, j])
                        edges_v.extend([j, i])
                        edge_types.extend([2, 2])
                        weight = float(abs(corr_matrix[i, j]))
                        edge_weights.extend([weight, weight])

        if not edges_u:
            # Fallback: add self-loops to prevent PyG crash on empty graph
            num_nodes = self.universe.get_num_nodes()
            for i in range(num_nodes):
                edges_u.append(i)
                edges_v.append(i)
                edge_types.append(0)
                edge_weights.append(1.0)
            
        edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long)
        edge_type = torch.tensor(edge_types, dtype=torch.long)
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)
        
        return {
            'edge_index': edge_index,
            'edge_type': edge_type,
            'edge_weight': edge_weight
        }

    def precompute_all_graphs(self, output_dir="data/processed/graphs"):
        """Precomputes and saves the graph structure for every day."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Precomputing graphs for {len(self.raw_returns.index)} days...")
        
        valid_dates = []
        
        # Skip the initial lookback window
        for date in tqdm(self.raw_returns.index[self.lookback_window:], desc="Building Daily Graphs"):
            graph_data = self.build_daily_graph(date)
            
            if graph_data is not None:
                file_name = f"graph_{date.strftime('%Y%m%d')}.pt"
                torch.save(graph_data, out_path / file_name)
                valid_dates.append(date)
                
        # Save a list of valid dates to help the Dataset loader later
        pd.Series(valid_dates).to_csv(out_path / "valid_dates.csv", index=False)
        logger.info(f"Graph precomputations complete. Saved {len(valid_dates)} snapshots.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    builder = GraphBuilder()
    builder.precompute_all_graphs()
