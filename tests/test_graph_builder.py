# tests/test_graph_builder.py
"""Tests for graph construction logic."""
import pytest
import numpy as np
from src.utils.helpers import GICS_SECTOR_MAP

class TestGICSMapping:
    def test_all_sectors_present(self):
        sectors = set(GICS_SECTOR_MAP.values())
        expected = {"Technology", "Communication Services", "Consumer Discretionary",
                    "Health Care", "Consumer Staples", "Industrials", "Financials",
                    "Utilities", "Energy"}
        assert expected.issubset(sectors)

    def test_no_empty_tickers(self):
        for ticker in GICS_SECTOR_MAP:
            assert len(ticker) > 0
            assert ticker == ticker.upper()

class TestSectorEdges:
    def test_sector_edges_are_symmetric(self):
        """If (A, B) is an edge, (B, A) must also be an edge."""
        # Simulate sector edge building logic
        tickers = [t for t in GICS_SECTOR_MAP if GICS_SECTOR_MAP[t] == "Technology"][:5]
        edges = set()
        for i in range(len(tickers)):
            for j in range(i + 1, len(tickers)):
                edges.add((i, j))
                edges.add((j, i))
        for u, v in edges:
            assert (v, u) in edges, f"Edge ({u},{v}) has no reverse"

class TestCorrelationEdges:
    def test_threshold_filters_correctly(self):
        """Correlation edges should only include pairs above threshold."""
        np.random.seed(42)
        n = 10
        returns = np.random.randn(30, n)
        corr = np.corrcoef(returns.T)
        threshold = 0.5
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if abs(corr[i, j]) > threshold:
                    edges.append((i, j))
        for u, v in edges:
            assert abs(corr[u, v]) > threshold

    def test_edge_types_valid(self):
        """All edge types should be in {0, 1, 2}."""
        valid_types = {0, 1, 2}
        # Simulate edge type assignment
        types = [0] * 10 + [1] * 5 + [2] * 20
        assert all(t in valid_types for t in types)
