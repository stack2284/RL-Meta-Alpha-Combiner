# tests/test_graph_builder.py
"""Offline tests for multi-relational GraphBuilder."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.graph_builder import GraphBuilder
from src.data.universe import UniverseManager
from src.utils.helpers import GICS_SECTOR_MAP
from src.utils.regime import RegimeDetector


def _write_synthetic_features(
    features_path,
    tickers,
    dates,
    raw_returns: np.ndarray,
    zscored_ret_1d: np.ndarray = None,
):
    """Write a synthetic features.parquet with MultiIndex (Date, Ticker)."""
    n_days, n_tickers = raw_returns.shape
    assert len(dates) == n_days
    assert len(tickers) == n_tickers

    if zscored_ret_1d is None:
        mean = raw_returns.mean(axis=1, keepdims=True)
        std = raw_returns.std(axis=1, keepdims=True) + 1e-8
        zscored_ret_1d = (raw_returns - mean) / std

    closes = 100.0 * np.cumprod(1.0 + raw_returns, axis=0)
    rows = []
    for t_idx, dt in enumerate(dates):
        for s_idx, ticker in enumerate(tickers):
            rows.append(
                {
                    "Date": dt,
                    "Ticker": ticker,
                    "Close": float(closes[t_idx, s_idx]),
                    "raw_ret_1d": float(raw_returns[t_idx, s_idx]),
                    "ret_1d": float(zscored_ret_1d[t_idx, s_idx]),
                    "ret_5d": 0.0,
                    "ret_20d": 0.0,
                    "vol_10d": 0.1,
                    "vol_20d": 0.1,
                    "log_volume": 10.0,
                    "log_dollar_volume": 15.0,
                    "target_ret_1d": float(raw_returns[min(t_idx + 1, n_days - 1), s_idx]),
                    "target_rank": float((s_idx + 1) / n_tickers),
                }
            )
    df = pd.DataFrame(rows).set_index(["Date", "Ticker"]).sort_index()
    df.to_parquet(features_path)
    return df


def _make_fixed_regime_detector(dates, regime_values):
    det = RegimeDetector()
    det.regime_map = pd.Series(regime_values, index=pd.DatetimeIndex(dates), dtype=int)
    return det


class TestGICSMapping:
    def test_all_sectors_present(self):
        sectors = set(GICS_SECTOR_MAP.values())
        expected = {
            "Technology",
            "Communication Services",
            "Consumer Discretionary",
            "Health Care",
            "Consumer Staples",
            "Industrials",
            "Financials",
            "Utilities",
            "Energy",
        }
        assert expected.issubset(sectors)

    def test_no_empty_tickers(self):
        for ticker in GICS_SECTOR_MAP:
            assert len(ticker) > 0
            assert ticker == ticker.upper()


class TestGraphBuilder:
    def test_sector_and_supply_chain_edges_are_symmetric(self, tmp_path):
        tickers = ["AAPL", "AMGN", "GILD", "MSFT"]
        dates = pd.date_range("2023-01-02", periods=25, freq="B")
        rng = np.random.default_rng(42)
        raw_rets = rng.normal(0.0, 0.01, size=(len(dates), len(tickers)))

        features_path = tmp_path / "features.parquet"
        _write_synthetic_features(features_path, tickers, dates, raw_rets)

        supply_path = tmp_path / "supply_chain.csv"
        pd.DataFrame(
            [{"supplier_ticker": "AAPL", "customer_ticker": "AMGN"}]
        ).to_csv(supply_path, index=False)

        universe = UniverseManager(tickers=tickers)
        regime_det = _make_fixed_regime_detector(dates, [0] * len(dates))

        builder = GraphBuilder(
            features_path=str(features_path),
            supply_chain_path=str(supply_path),
            lookback_window=10,
            regime_thresholds={"calm": 0.99, "volatile": 0.99},
            universe=universe,
            regime_detector=regime_det,
        )

        graph = builder.build_daily_graph(dates[15])
        edge_index = graph["edge_index"]
        edge_type = graph["edge_type"]

        sector_edges = {
            (int(edge_index[0, k]), int(edge_index[1, k]))
            for k in range(len(edge_type))
            if int(edge_type[k]) == 0
        }
        supply_edges = {
            (int(edge_index[0, k]), int(edge_index[1, k]))
            for k in range(len(edge_type))
            if int(edge_type[k]) == 1
        }

        aapl = universe.get_index("AAPL")
        msft = universe.get_index("MSFT")
        amgn = universe.get_index("AMGN")
        gild = universe.get_index("GILD")

        # AAPL-MSFT (Tech) and AMGN-GILD (Health Care) are bidirectional sector edges
        assert sector_edges == {(aapl, msft), (msft, aapl), (amgn, gild), (gild, amgn)}
        # AAPL-AMGN is a bidirectional supply chain edge
        assert supply_edges == {(aapl, amgn), (amgn, aapl)}
        assert set(edge_type.tolist()).issubset({0, 1, 2})

    def test_correlation_uses_raw_returns_and_regime_threshold(self, tmp_path):
        tickers = ["AAPL", "AMGN", "GILD", "MSFT"]
        dates = pd.date_range("2023-01-02", periods=45, freq="B")
        rng = np.random.default_rng(123)

        # Build deterministic raw returns where AAPL (idx 0) and MSFT (idx 3) have
        # exact rolling 25-day correlation 0.70 (above volatile=0.60, below calm=0.80)
        k = np.arange(len(dates), dtype=float)
        u = np.cos(2.0 * np.pi * k / 25.0)
        v = np.sin(2.0 * np.pi * k / 25.0)
        raw_rets = rng.normal(0.0, 0.01, size=(len(dates), len(tickers)))
        raw_rets[:, 0] = 0.01 * u
        raw_rets[:, 3] = 0.01 * (0.70 * u + np.sqrt(1.0 - 0.70 ** 2) * v)

        # Rolling 25-day raw correlation before day 35 is exactly 0.70
        corr_35 = np.corrcoef(raw_rets[10:35, 0], raw_rets[10:35, 3])[0, 1]
        assert 0.65 < abs(corr_35) < 0.75

        # Deliberately set z-scored ret_1d to uncorrelated noise to prove raw_ret_1d is used
        uncorr_z = rng.normal(0.0, 1.0, size=(len(dates), len(tickers)))

        features_path = tmp_path / "features.parquet"
        _write_synthetic_features(
            features_path, tickers, dates, raw_rets, zscored_ret_1d=uncorr_z
        )

        universe = UniverseManager(tickers=tickers)
        calm_regimes = [0] * len(dates)
        vol_regimes = [1] * len(dates)

        builder_calm = GraphBuilder(
            features_path=str(features_path),
            supply_chain_path=str(tmp_path / "missing.csv"),
            lookback_window=25,
            regime_thresholds={"calm": 0.80, "volatile": 0.60},
            universe=universe,
            regime_detector=_make_fixed_regime_detector(dates, calm_regimes),
        )
        builder_vol = GraphBuilder(
            features_path=str(features_path),
            supply_chain_path=str(tmp_path / "missing.csv"),
            lookback_window=25,
            regime_thresholds={"calm": 0.80, "volatile": 0.60},
            universe=universe,
            regime_detector=_make_fixed_regime_detector(dates, vol_regimes),
        )

        g_calm = builder_calm.build_daily_graph(dates[35])
        g_vol = builder_vol.build_daily_graph(dates[35])

        def _corr_edges(graph):
            ei, et = graph["edge_index"], graph["edge_type"]
            return {
                (int(ei[0, k]), int(ei[1, k]))
                for k in range(len(et))
                if int(et[k]) == 2
            }

        aapl = universe.get_index("AAPL")
        msft = universe.get_index("MSFT")

        assert (aapl, msft) not in _corr_edges(g_calm)
        assert (aapl, msft) in _corr_edges(g_vol)
        assert (msft, aapl) in _corr_edges(g_vol)

    def test_precompute_all_graphs_causal_and_saves_files(self, tmp_path):
        tickers = ["AAPL", "AMGN", "GILD", "MSFT"]
        dates = pd.date_range("2023-01-02", periods=30, freq="B")
        rng = np.random.default_rng(5)
        raw_rets_a = rng.normal(0.0, 0.01, size=(len(dates), len(tickers)))
        raw_rets_b = raw_rets_a.copy()
        # Mutate returns strictly on/after day 20
        raw_rets_b[20:, :] = 0.5 * np.ones_like(raw_rets_b[20:, :])

        feat_a = tmp_path / "features_a.parquet"
        feat_b = tmp_path / "features_b.parquet"
        _write_synthetic_features(feat_a, tickers, dates, raw_rets_a)
        _write_synthetic_features(feat_b, tickers, dates, raw_rets_b)

        universe = UniverseManager(tickers=tickers)
        regime_det = _make_fixed_regime_detector(dates, [1] * len(dates))

        builder_a = GraphBuilder(
            features_path=str(feat_a),
            supply_chain_path=str(tmp_path / "missing.csv"),
            lookback_window=10,
            regime_thresholds={"calm": 0.80, "volatile": 0.40},
            universe=universe,
            regime_detector=regime_det,
        )
        builder_b = GraphBuilder(
            features_path=str(feat_b),
            supply_chain_path=str(tmp_path / "missing.csv"),
            lookback_window=10,
            regime_thresholds={"calm": 0.80, "volatile": 0.40},
            universe=universe,
            regime_detector=regime_det,
        )

        # Graph on day 20 uses strictly past days [10..19], so must be identical
        ga = builder_a.build_daily_graph(dates[20])
        gb = builder_b.build_daily_graph(dates[20])
        assert torch.equal(ga["edge_index"], gb["edge_index"])
        assert torch.equal(ga["edge_type"], gb["edge_type"])
        assert torch.allclose(ga["edge_weight"], gb["edge_weight"])

        out_dir = tmp_path / "graphs"
        builder_a.precompute_all_graphs(output_dir=str(out_dir))
        valid_dates = pd.read_csv(out_dir / "valid_dates.csv")
        assert len(valid_dates) == len(dates) - 10
        first_file = out_dir / f"graph_{dates[10].strftime('%Y%m%d')}.pt"
        assert first_file.exists()

    def test_default_universe_uses_features_not_raw_data(self, tmp_path):
        """GraphBuilder must align node indices with features.parquet even if raw_data has extra tickers."""
        feature_tickers = ["AAPL", "AMGN", "MSFT"]
        dates = pd.date_range("2023-01-02", periods=25, freq="B")
        rng = np.random.default_rng(7)
        raw_rets = rng.normal(0.0, 0.01, size=(len(dates), len(feature_tickers)))

        features_path = tmp_path / "features.parquet"
        _write_synthetic_features(features_path, feature_tickers, dates, raw_rets)

        raw_data_path = tmp_path / "raw_ohlcv.parquet"
        pd.DataFrame(
            {"Ticker": ["AAAA_DROPPED"] + feature_tickers + ["ZZZZ_DROPPED"]}
        ).to_parquet(raw_data_path)

        builder = GraphBuilder(
            features_path=str(features_path),
            supply_chain_path=str(tmp_path / "missing.csv"),
            lookback_window=10,
            regime_thresholds={"calm": 0.99, "volatile": 0.99},
            universe=None,
            regime_detector=_make_fixed_regime_detector(dates, [0] * len(dates)),
            raw_data_path=str(raw_data_path),
        )

        assert builder.universe.tickers == sorted(feature_tickers)
        assert builder.universe.get_num_nodes() == len(feature_tickers)
        graph = builder.build_daily_graph(dates[15])
        assert int(graph["edge_index"].max()) < len(feature_tickers)
