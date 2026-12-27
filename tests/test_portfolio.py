# tests/test_portfolio.py
"""Tests for portfolio construction and metrics."""
import pytest
import numpy as np
import pandas as pd
from src.portfolio.constructor import QuintilePortfolioConstructor
from src.portfolio.metrics import compute_all_metrics
from src.utils.helpers import GICS_SECTOR_MAP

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
        np.random.seed(42)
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
            assert abs(net) <= 0.0201
        assert sum(abs(w) for w in weights.values()) == pytest.approx(2.0, abs=1e-4)
        assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)

    def test_sector_neutrality_no_sign_flips_and_renormalized_exposure(self):
        """Heavily skewed sector scores must keep signs and hit target gross/net exposure."""
        tickers = [f"T{i}" for i in range(50)]
        sector_map = {f"T{i}": "Tech" if i < 25 else "Health" for i in range(50)}

        # Top 10: 8 Tech + 2 Health; Bottom 10: 2 Tech + 8 Health
        scores = np.zeros(50)
        for i in range(8):
            scores[i] = 10.0 - i * 0.1          # Tech longs
        for i in range(25, 27):
            scores[i] = 9.0 - (i - 25) * 0.1    # Health longs
        for i in range(23, 25):
            scores[i] = -9.0 - (i - 23) * 0.1   # Tech shorts
        for i in range(42, 50):
            scores[i] = -10.0 - (i - 42) * 0.1  # Health shorts

        raw_c = QuintilePortfolioConstructor(num_quantiles=5, gross_exposure=2.0)
        raw_weights = raw_c.construct_weights(scores, tickers)

        sec_c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
        )
        weights = sec_c.construct_weights(scores, tickers)

        for t in tickers:
            if raw_weights[t] > 0:
                assert weights[t] >= 0.0, f"Long position {t} flipped negative: {weights[t]}"
            elif raw_weights[t] < 0:
                assert weights[t] <= 0.0, f"Short position {t} flipped positive: {weights[t]}"
            else:
                assert weights[t] == 0.0

        for sector in ["Tech", "Health"]:
            sec_net = sum(weights[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.02 + 1e-5

        gross = sum(abs(w) for w in weights.values())
        net = sum(weights.values())
        assert gross == pytest.approx(2.0, abs=1e-4)
        assert net == pytest.approx(0.0, abs=1e-4)

    def test_sector_neutrality_unequal_weights_never_flip_sign(self):
        """Unequal contributor weights must scale multiplicatively without flipping sign."""
        sector_map = {
            "T1": "Tech",
            "T2": "Tech",
            "T3": "Tech",
            "H1": "Health",
            "H2": "Health",
        }
        c = QuintilePortfolioConstructor(
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
        )
        # Old subtractive code reduced T1 (0.01) by 0.24 -> -0.23 (sign flip!)
        initial = {"T1": 0.01, "T2": 0.99, "T3": -0.50, "H1": 0.0, "H2": -0.50}
        adjusted = c._apply_sector_neutrality(initial)

        assert adjusted["T1"] >= 0.0
        assert adjusted["T2"] >= 0.0
        assert adjusted["T3"] <= 0.0
        assert adjusted["H2"] <= 0.0
        for sector in ["Tech", "Health"]:
            sec_net = sum(adjusted[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.02 + 1e-5

    def test_net_exposure_target_supported(self):
        tickers = [f"T{i}" for i in range(40)]
        sector_map = {f"T{i}": "Tech" if i < 20 else "Health" for i in range(40)}
        scores = np.zeros(40)
        # 4 longs and 4 shorts in each sector
        scores[0:4] = [10, 9, 8, 7]
        scores[20:24] = [6, 5, 4, 3]
        scores[16:20] = [-3, -4, -5, -6]
        scores[36:40] = [-7, -8, -9, -10]

        c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.2,
            sector_neutrality_limit=0.15,
            sector_map=sector_map,
        )
        weights = c.construct_weights(scores, tickers)
        assert sum(abs(w) for w in weights.values()) == pytest.approx(2.0, abs=1e-4)
        assert sum(weights.values()) == pytest.approx(0.2, abs=1e-4)
        for sector in ["Tech", "Health"]:
            sec_net = sum(weights[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.15 + 1e-5

    def test_infeasible_single_sided_sectors_preserve_signs_and_bounds(self):
        """If all longs are in Tech and all shorts in Health, bounds & signs still hold."""
        tickers = [f"T{i}" for i in range(20)]
        sector_map = {f"T{i}": "Tech" if i < 10 else "Health" for i in range(20)}
        scores = np.arange(20, 0, -1, dtype=float)  # All top in Tech, all bottom in Health

        c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
        )
        weights = c.construct_weights(scores, tickers)

        for t in tickers[:4]:
            assert weights[t] >= 0.0
        for t in tickers[-4:]:
            assert weights[t] <= 0.0
        for sector in ["Tech", "Health"]:
            sec_net = sum(weights[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.02 + 1e-5
        assert sum(weights.values()) == pytest.approx(0.0, abs=1e-5)

    def test_sector_neutrality_mixed_plus_multiple_single_sided_sectors(self):
        """Mixed sector plus >=2 single-sided sectors must converge to target gross/net."""
        sector_map = {
            "T_L": "Tech",
            "T_S": "Tech",
            "S1": "Health",
            "S2": "Energy",
            "S3": "Utilities",
            "S4": "Financials",
        }
        c = QuintilePortfolioConstructor(
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
        )
        initial = {
            "T_L": 0.20,
            "T_S": -1.00,
            "S1": 0.20,
            "S2": 0.20,
            "S3": 0.20,
            "S4": 0.20,
        }
        weights = c._apply_sector_neutrality(initial)

        for t, w in initial.items():
            if w > 0:
                assert weights[t] >= 0.0
            elif w < 0:
                assert weights[t] <= 0.0
        for sector in set(sector_map.values()):
            sec_net = sum(weights[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.02 + 1e-5
        assert sum(abs(w) for w in weights.values()) == pytest.approx(2.0, abs=1e-4)
        assert sum(weights.values()) == pytest.approx(0.0, abs=1e-4)

    def test_sector_neutrality_mixed_fallback_enforces_net_target(self):
        """Fallback rebalancing must enforce net_exposure_target even when mixed sectors exist."""
        sector_map = {
            "T_L": "Tech",
            "T_S": "Tech",
            "S1": "Health",
            "S2": "Energy",
            "S3": "Utilities",
            "S4": "Financials",
        }
        c = QuintilePortfolioConstructor(
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
        )
        initial = {
            "T_L": 0.20,
            "T_S": -1.00,
            "S1": 0.20,
            "S2": 0.20,
            "S3": 0.20,
            "S4": 0.20,
        }
        weights = c._apply_sector_neutrality(initial, max_iter=1)

        for t, w in initial.items():
            if w > 0:
                assert weights[t] >= 0.0
            elif w < 0:
                assert weights[t] <= 0.0
        for sector in set(sector_map.values()):
            sec_net = sum(weights[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.02 + 1e-5
        assert sum(weights.values()) == pytest.approx(0.0, abs=1e-5)

    @staticmethod
    def _concentrated_sector_case():
        tickers = [f"T{i}" for i in range(50)] + [f"H{i}" for i in range(50)]
        sector_map = {t: "Tech" if t.startswith("T") else "Health" for t in tickers}

        # Top 20: 1 Tech + 19 Health; Bottom 20: 19 Tech + 1 Health
        scores = np.zeros(100)
        scores[0] = 10.0  # T0: sole Tech long
        scores[50:69] = np.linspace(9.0, 1.0, 19)  # H0..H18: Health longs
        scores[31:50] = np.linspace(-1.0, -9.0, 19)  # T31..T49: Tech shorts
        scores[99] = -10.0  # H49: sole Health short
        long_picks = ["T0"] + [f"H{i}" for i in range(19)]
        short_picks = [f"T{i}" for i in range(31, 50)] + ["H49"]
        return tickers, sector_map, scores, long_picks, short_picks

    def test_max_position_weight_none_allows_uncapped_weights(self):
        """max_position_weight=None leaves concentrated sector weights uncapped."""
        tickers, sector_map, scores, _, _ = self._concentrated_sector_case()
        weights = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
            max_position_weight=None,
        ).construct_weights(scores, tickers)

        max_abs = max(abs(w) for w in weights.values())
        assert max_abs > 0.10
        assert max_abs == pytest.approx(0.49, abs=1e-6)
        assert sum(abs(w) for w in weights.values()) == pytest.approx(2.0, abs=1e-6)
        assert sum(weights.values()) == pytest.approx(0.0, abs=1e-6)

    def test_max_position_weight_random_gics_guarantees_and_gross(self):
        """Random scores with GICS_SECTOR_MAP and 0.10 cap satisfy all guarantees and keep high gross."""
        tickers = list(GICS_SECTOR_MAP.keys())
        cap = 0.10
        limit = 0.02
        gross_target = 2.0
        net_target = 0.0
        tol = 1e-6

        raw_c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=gross_target,
            net_exposure_target=net_target,
        )
        capped_c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=gross_target,
            net_exposure_target=net_target,
            sector_neutrality_limit=limit,
            sector_map=GICS_SECTOR_MAP,
            max_position_weight=cap,
        )

        sectors = {}
        for t, s in GICS_SECTOR_MAP.items():
            sectors.setdefault(s, []).append(t)

        grosses = []
        for seed in range(50):
            rng = np.random.default_rng(seed)
            scores = rng.standard_normal(len(tickers))
            raw_weights = raw_c.construct_weights(scores, tickers)
            weights = capped_c.construct_weights(scores, tickers)

            for t in tickers:
                w = weights[t]
                assert abs(w) <= cap + tol
                if raw_weights[t] > 0:
                    assert w >= 0.0
                elif raw_weights[t] < 0:
                    assert w <= 0.0
                else:
                    assert w == 0.0

            for sector_tickers in sectors.values():
                sec_net = sum(weights[t] for t in sector_tickers)
                assert abs(sec_net) <= limit + tol

            gross = sum(abs(w) for w in weights.values())
            net = sum(weights.values())
            assert gross <= gross_target + tol
            assert abs(net - net_target) <= tol
            grosses.append(gross)

        assert np.mean(grosses) > 1.5

    def test_max_position_weight_caps_concentrated_sector(self):
        """A skewed sector draw exceeding 0.10 uncapped stays within 0.10 when capped."""
        tickers, sector_map, scores, long_picks, short_picks = (
            self._concentrated_sector_case()
        )

        uncapped = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
        ).construct_weights(scores, tickers)

        capped = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map=sector_map,
            max_position_weight=0.10,
        ).construct_weights(scores, tickers)

        assert max(abs(w) for w in uncapped.values()) > 0.10
        assert max(abs(w) for w in capped.values()) <= 0.10 + 1e-6
        for sector in ["Tech", "Health"]:
            sec_net = sum(capped[t] for t, s in sector_map.items() if s == sector)
            assert abs(sec_net) <= 0.02 + 1e-6
        assert sum(capped.values()) == pytest.approx(0.0, abs=1e-6)
        gross = sum(abs(w) for w in capped.values())
        assert 0.3 < gross <= 2.0 + 1e-6
        assert all(capped[t] >= 0.0 for t in long_picks)
        assert all(capped[t] <= 0.0 for t in short_picks)
        assert any(capped[t] > 0.0 for t in long_picks)
        assert any(capped[t] < 0.0 for t in short_picks)

    def test_max_position_weight_without_sector_map(self):
        """Position cap also applies when no sector_map is provided."""
        tickers = [f"T{i}" for i in range(20)]
        scores = np.arange(20, 0, -1, dtype=float)
        c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            max_position_weight=0.10,
        )
        weights = c.construct_weights(scores, tickers)
        assert max(abs(w) for w in weights.values()) == pytest.approx(0.10, abs=1e-6)
        assert sum(abs(w) for w in weights.values()) == pytest.approx(0.80, abs=1e-6)
        assert sum(weights.values()) == pytest.approx(0.0, abs=1e-6)
        for t in tickers[:4]:
            assert weights[t] > 0.0
        for t in tickers[-4:]:
            assert weights[t] < 0.0

        # Non-zero net_exposure_target stays feasible by shrinking the uncapped side
        tickers_50 = [f"S{i}" for i in range(50)]
        scores_50 = np.arange(50, 0, -1, dtype=float)
        c_net = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.2,
            max_position_weight=0.10,
        )
        w_net = c_net.construct_weights(scores_50, tickers_50)
        assert max(abs(w) for w in w_net.values()) <= 0.10 + 1e-6
        assert sum(w_net.values()) == pytest.approx(0.2, abs=1e-6)
        assert sum(abs(w) for w in w_net.values()) == pytest.approx(1.8, abs=1e-6)

    @pytest.mark.parametrize(
        "net_target,cap,num_sectors,sector_limit,expected_gross",
        [
            (-0.2, 0.10, 0, 0.02, 1.8),
            (0.2, 0.05, 5, 0.10, 0.8),
        ],
    )
    def test_max_position_weight_nonzero_net_exposure_targets(
        self, net_target, cap, num_sectors, sector_limit, expected_gross
    ):
        """Position caps preserve non-zero net targets with and without sector constraints."""
        tickers = [f"S{i}" for i in range(50)]
        scores = np.arange(50, 0, -1, dtype=float)
        sector_map = (
            {t: f"Sec{i % num_sectors}" for i, t in enumerate(tickers)}
            if num_sectors
            else None
        )
        c = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=net_target,
            sector_neutrality_limit=sector_limit,
            sector_map=sector_map,
            max_position_weight=cap,
        )
        weights = c.construct_weights(scores, tickers)

        assert max(abs(w) for w in weights.values()) <= cap + 1e-6
        assert sum(weights.values()) == pytest.approx(net_target, abs=1e-6)
        gross = sum(abs(w) for w in weights.values())
        assert gross <= 2.0 + 1e-6
        assert gross == pytest.approx(expected_gross, abs=1e-6)
        if sector_map is not None:
            for sector in set(sector_map.values()):
                sec_net = sum(weights[t] for t, s in sector_map.items() if s == sector)
                assert abs(sec_net) <= sector_limit + 1e-6

    @pytest.mark.parametrize("bad_cap", [0, 0.0, -0.05, float("nan"), float("inf")])
    def test_max_position_weight_invalid_raises(self, bad_cap):
        with pytest.raises(ValueError):
            QuintilePortfolioConstructor(max_position_weight=bad_cap)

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
