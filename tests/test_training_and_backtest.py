# tests/test_training_and_backtest.py
"""
Offline tests for PurgedWalkForwardCV (separate untouched test windows),
consecutive-date turnover penalty, W&B disabled by default, STGNNDataset
alignment, and end-to-end Backtester P&L / cost / fold-boundary carry.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from scripts.train import should_use_wandb
from src.data.dataset import STGNNDataset, stgnn_collate_fn
from src.data.universe import UniverseManager
from src.models.stgnn import STGNN
from src.portfolio.backtester import Backtester
from src.portfolio.constructor import QuintilePortfolioConstructor
from src.training.trainer import STGNNTrainer
from src.training.validation import PurgedWalkForwardCV


def _minimal_config(epochs: int = 2) -> dict:
    return {
        "data": {
            "lookback_window": 5,
            "features": [
                "ret_1d",
                "ret_5d",
                "ret_20d",
                "vol_10d",
                "vol_20d",
                "log_volume",
                "log_dollar_volume",
            ],
        },
        "model": {
            "temporal_encoder": {
                "type": "gru",
                "hidden_dim": 16,
                "num_layers": 1,
                "dropout": 0.0,
            },
            "spatial_encoder": {
                "hidden_dim": 16,
                "num_relations": 3,
                "heads_layer1": 2,
                "dropout": 0.0,
            },
            "prediction_head": {"hidden_dim": 8, "dropout": 0.0},
        },
        "training": {
            "use_wandb": False,
            "epochs": epochs,
            "learning_rate": 0.005,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "early_stopping_patience": 5,
            "scheduler": {"type": "one_cycle", "max_lr": 0.01, "pct_start": 0.3},
            "loss_weights": {
                "rank_loss": 0.5,
                "ic_loss": 0.5,
                "turnover_penalty": 0.01,
            },
        },
        "portfolio": {
            "num_quantiles": 5,
            "gross_exposure": 2.0,
            "net_exposure_target": 0.0,
            "sector_neutrality_limit": 0.02,
            "transaction_cost_bps": 10,
            "short_borrow_cost_annual": 0.252,
        },
    }


def _build_synthetic_pipeline_files(
    tmp_path: Path,
    tickers: list,
    n_days: int = 60,
    fixed_target_returns: dict = None,
):
    dates = pd.date_range("2023-01-02", periods=n_days, freq="B")
    rng = np.random.default_rng(101)
    n_tickers = len(tickers)

    rows = []
    for t_idx, dt in enumerate(dates):
        for s_idx, ticker in enumerate(tickers):
            t_ret = (
                fixed_target_returns[ticker]
                if fixed_target_returns is not None
                else float(rng.normal(0.0, 0.01))
            )
            rows.append(
                {
                    "Date": dt,
                    "Ticker": ticker,
                    "Close": 100.0 + t_idx + s_idx,
                    "raw_ret_1d": float(rng.normal(0.0, 0.01)),
                    "ret_1d": float(t_idx * 10 + s_idx * 0.1 + 0.01),
                    "ret_5d": float(t_idx * 10 + s_idx * 0.1 + 0.02),
                    "ret_20d": float(t_idx * 10 + s_idx * 0.1 + 0.03),
                    "vol_10d": float(t_idx * 10 + s_idx * 0.1 + 0.04),
                    "vol_20d": float(t_idx * 10 + s_idx * 0.1 + 0.05),
                    "log_volume": float(t_idx * 10 + s_idx * 0.1 + 0.06),
                    "log_dollar_volume": float(t_idx * 10 + s_idx * 0.1 + 0.07),
                    "target_ret_1d": t_ret,
                    "target_rank": float((s_idx + 1) / n_tickers),
                }
            )

    features_path = tmp_path / "features.parquet"
    pd.DataFrame(rows).set_index(["Date", "Ticker"]).sort_index().to_parquet(
        features_path
    )

    graphs_dir = tmp_path / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    # Simple bidirectional ring graph
    src_nodes = list(range(n_tickers)) + [(i + 1) % n_tickers for i in range(n_tickers)]
    dst_nodes = [(i + 1) % n_tickers for i in range(n_tickers)] + list(range(n_tickers))
    graph_data = {
        "edge_index": torch.tensor([src_nodes, dst_nodes], dtype=torch.long),
        "edge_type": torch.zeros(len(src_nodes), dtype=torch.long),
        "edge_weight": torch.ones(len(src_nodes), dtype=torch.float),
    }

    for dt in dates:
        torch.save(graph_data, graphs_dir / f"graph_{dt.strftime('%Y%m%d')}.pt")
    pd.Series(dates).to_csv(graphs_dir / "valid_dates.csv", index=False)

    return features_path, graphs_dir, dates


class _ConstantScoreModel(nn.Module):
    """Deterministic model returning fixed scores for exact backtest P&L checks."""

    def __init__(self, scores_vec: list):
        super().__init__()
        self.scores = nn.Parameter(
            torch.tensor(scores_vec, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x_window, edge_indices, edge_types):
        B = x_window.shape[0]
        return self.scores.unsqueeze(0).expand(B, -1)


class TestPurgedWalkForwardCV:
    def test_splits_separate_train_val_and_untouched_test_with_embargo(self):
        dates = pd.date_range("2022-01-03", periods=240, freq="B")
        cv = PurgedWalkForwardCV(
            start_date="2022-01-01",
            end_date="2025-01-01",
            n_splits=3,
            train_days=80,
            val_days=30,
            test_days=30,
            embargo_days=5,
        )
        splits = cv.get_splits(dates)
        assert len(splits) == 3

        date_pos = {d: idx for idx, d in enumerate(dates)}
        prev_test_end = None

        for split in splits:
            assert len(split) == 6
            t_start, t_end, v_start, v_end, test_start, test_end = [
                pd.Timestamp(s) for s in split
            ]
            assert t_start < t_end < v_start < v_end < test_start <= test_end

            # Exact embargo gaps: strictly 5 trading days between train->val and val->test
            assert date_pos[v_start] - date_pos[t_end] - 1 == 5
            assert date_pos[test_start] - date_pos[v_end] - 1 == 5

            # Consecutive OOS test windows must not overlap
            if prev_test_end is not None:
                assert prev_test_end < test_start
            prev_test_end = test_end


class TestTurnoverPenaltyAndWandb:
    def test_turnover_penalty_zero_for_non_consecutive_dates(self):
        config = _minimal_config()
        model = STGNN.from_config(config)
        trainer = STGNNTrainer(model, config, device="cpu")

        dates = [
            pd.Timestamp("2023-01-02"),
            pd.Timestamp("2023-01-12"),
            pd.Timestamp("2023-01-25"),
        ]
        scores = torch.tensor(
            [[0.0, 0.0], [10.0, -10.0], [-5.0, 5.0]], dtype=torch.float32
        )
        penalty = trainer._compute_turnover_penalty(scores, dates)
        assert penalty.item() == pytest.approx(0.0, abs=1e-7)

    def test_turnover_penalty_only_between_consecutive_business_days(self):
        config = _minimal_config()
        model = STGNN.from_config(config)
        trainer = STGNNTrainer(model, config, device="cpu")

        # Mon + Tue are consecutive; Tue -> two weeks later is NOT; Fri -> Mon IS
        dates = [
            pd.Timestamp("2023-01-17"),  # unsorted order on purpose
            pd.Timestamp("2023-01-02"),  # Mon
            pd.Timestamp("2023-01-03"),  # Tue
        ]
        scores = torch.tensor(
            [[100.0, -100.0], [1.0, 2.0], [3.0, 4.0]], dtype=torch.float32
        )
        # Only (2023-01-02, 2023-01-03) is consecutive -> |3-1|=2 and |4-2|=2 -> mean=2.0
        penalty = trainer._compute_turnover_penalty(scores, dates)
        assert penalty.item() == pytest.approx(2.0, abs=1e-6)

        # Friday -> Monday is consecutive (1 business day)
        fri_mon = [pd.Timestamp("2023-01-06"), pd.Timestamp("2023-01-09")]
        fm_scores = torch.tensor([[1.0, 1.0], [4.0, 4.0]], dtype=torch.float32)
        assert trainer._compute_turnover_penalty(fm_scores, fri_mon).item() == pytest.approx(
            3.0, abs=1e-6
        )

        # Monday -> Wednesday (skipped Tuesday) is NOT consecutive
        mon_wed = [pd.Timestamp("2023-01-02"), pd.Timestamp("2023-01-04")]
        assert trainer._compute_turnover_penalty(fm_scores, mon_wed).item() == pytest.approx(
            0.0, abs=1e-7
        )

    def test_turnover_penalty_respects_trading_calendar_holidays(self):
        config = _minimal_config()
        model = STGNN.from_config(config)
        # Monday 2023-01-16 (MLK holiday) absent from trading calendar
        calendar = [pd.Timestamp("2023-01-13"), pd.Timestamp("2023-01-17")]
        trainer = STGNNTrainer(model, config, device="cpu", trading_dates=calendar)

        scores = torch.tensor([[0.0, 0.0], [2.5, 2.5]], dtype=torch.float32)
        penalty = trainer._compute_turnover_penalty(scores, calendar)
        assert penalty.item() == pytest.approx(2.5, abs=1e-6)

    def test_turnover_penalty_handles_mixed_timestamp_resolutions(self):
        """Mixed pandas Timestamp units (s, us, ns) must sort chronologically."""
        config = _minimal_config()
        model = STGNN.from_config(config)
        trainer = STGNNTrainer(model, config, device="cpu")

        dates = [
            pd.Timestamp("2023-01-17").as_unit("ns"),
            pd.Timestamp("2023-01-03").as_unit("s"),
            pd.Timestamp("2023-01-02").as_unit("us"),
        ]
        scores = torch.tensor(
            [[100.0, -100.0], [3.0, 4.0], [1.0, 2.0]], dtype=torch.float32
        )
        penalty = trainer._compute_turnover_penalty(scores, dates)
        assert penalty.item() == pytest.approx(2.0, abs=1e-6)

    def test_wandb_off_by_default(self, monkeypatch):
        monkeypatch.delenv("USE_WANDB", raising=False)
        monkeypatch.delenv("WANDB_MODE", raising=False)

        with open("configs/default.yaml", "r") as f:
            default_cfg = yaml.safe_load(f)

        assert default_cfg["training"]["use_wandb"] is False
        assert should_use_wandb(default_cfg) is False

        monkeypatch.setenv("USE_WANDB", "1")
        assert should_use_wandb(default_cfg) is True

        monkeypatch.setenv("WANDB_MODE", "disabled")
        assert should_use_wandb(default_cfg) is False


class TestDatasetAndBacktesterOffline:
    def test_dataset_preserves_timestep_node_feature_alignment(self, tmp_path):
        tickers = ["A", "B", "C", "D", "E"]
        features_path, graphs_dir, _ = _build_synthetic_pipeline_files(
            tmp_path, tickers, n_days=12
        )
        ds = STGNNDataset(
            feature_path=str(features_path),
            graphs_dir=str(graphs_dir),
            lookback_window=5,
        )
        assert ds.tickers == tickers
        # Check exact encoded value at (t=3, ticker_idx=2, feat_idx=4 -> vol_20d)
        # Formula: t_idx * 10 + s_idx * 0.1 + 0.05 = 30.25
        assert ds.x[3, 2, 4].item() == pytest.approx(30.25, abs=1e-4)

    def test_train_and_backtest_use_separate_val_and_test_windows(self, tmp_path):
        tickers = ["AAPL", "AMGN", "AMZN", "AVGO", "GILD", "ISRG", "MSFT", "NVDA", "REGN", "VRTX"]
        features_path, graphs_dir, _ = _build_synthetic_pipeline_files(
            tmp_path, tickers, n_days=65
        )
        config = _minimal_config(epochs=2)
        ds = STGNNDataset(
            feature_path=str(features_path),
            graphs_dir=str(graphs_dir),
            lookback_window=config["data"]["lookback_window"],
        )

        valid_dates = pd.DatetimeIndex([ds.dates[i] for i in ds.valid_indices])
        date_to_pos = {ds.dates[i]: pos for pos, i in enumerate(ds.valid_indices)}

        cv = PurgedWalkForwardCV(
            start_date="2023-01-01",
            end_date="2024-01-01",
            n_splits=2,
            train_days=20,
            val_days=10,
            test_days=8,
            embargo_days=2,
        )
        splits = cv.get_splits(valid_dates)
        assert len(splits) == 2

        models_dir = tmp_path / "models"
        train_val_dates_per_fold = []
        expected_test_dates = set()

        for fold_idx, (t_start, t_end, v_start, v_end, test_start, test_end) in enumerate(splits):
            train_pos = [
                date_to_pos[d]
                for d in valid_dates
                if pd.Timestamp(t_start) <= d <= pd.Timestamp(t_end)
            ]
            val_pos = [
                date_to_pos[d]
                for d in valid_dates
                if pd.Timestamp(v_start) <= d <= pd.Timestamp(v_end)
            ]
            test_dates = {
                d
                for d in valid_dates
                if pd.Timestamp(test_start) <= d <= pd.Timestamp(test_end)
            }
            expected_test_dates |= test_dates
            train_val_dates_per_fold.append(
                {
                    d
                    for d in valid_dates
                    if (pd.Timestamp(t_start) <= d <= pd.Timestamp(t_end))
                    or (pd.Timestamp(v_start) <= d <= pd.Timestamp(v_end))
                }
            )
            assert test_dates.isdisjoint(train_val_dates_per_fold[-1])

            train_loader = DataLoader(
                Subset(ds, train_pos),
                batch_size=8,
                shuffle=False,
                collate_fn=stgnn_collate_fn,
            )
            val_loader = DataLoader(
                Subset(ds, val_pos),
                batch_size=8,
                shuffle=False,
                collate_fn=stgnn_collate_fn,
            )

            model = STGNN.from_config(config)
            trainer = STGNNTrainer(
                model,
                config,
                device="cpu",
                trading_dates=valid_dates,
                save_dir=str(models_dir),
            )
            trainer.train(train_loader, val_loader, fold_idx=fold_idx)
            assert (models_dir / f"best_model_fold_{fold_idx}.pt").exists()

        universe = UniverseManager(tickers=tickers)
        constructor = QuintilePortfolioConstructor(
            num_quantiles=5,
            gross_exposure=2.0,
            net_exposure_target=0.0,
            sector_neutrality_limit=0.02,
            sector_map={t: "Tech" if idx < 5 else "Health" for idx, t in enumerate(tickers)},
        )
        backtester = Backtester(
            model=STGNN.from_config(config),
            dataset=ds,
            universe=universe,
            constructor=constructor,
            config=config,
            device=torch.device("cpu"),
            features_path=str(features_path),
            models_dir=str(models_dir),
            rankings_path=str(tmp_path / "daily_rankings.parquet"),
        )

        # Reject legacy 4-tuple validation splits
        with pytest.raises(ValueError):
            backtester.run_full_backtest([(s[0], s[1], s[2], s[3]) for s in splits])

        returns_series, rankings_df = backtester.run_full_backtest(splits)
        assert set(returns_series.index) == expected_test_dates
        assert list(rankings_df.columns) == ds.tickers
        assert (tmp_path / "daily_rankings.parquet").exists()

    def test_backtester_exact_pnl_costs_and_fold_boundary_weight_carry(self, tmp_path):
        """Verify exact P&L, borrow cost, TC, and weight carry across fold boundaries."""
        tickers = ["A", "B", "C", "D", "E"]
        fixed_rets = {"A": 0.02, "B": 0.0, "C": 0.0, "D": 0.0, "E": -0.01}
        features_path, graphs_dir, _ = _build_synthetic_pipeline_files(
            tmp_path, tickers, n_days=25, fixed_target_returns=fixed_rets
        )
        config = _minimal_config()
        ds = STGNNDataset(
            feature_path=str(features_path),
            graphs_dir=str(graphs_dir),
            lookback_window=5,
        )
        valid_dates = pd.DatetimeIndex([ds.dates[i] for i in ds.valid_indices])

        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        # Fold 0 and Fold 1 output identical scores: A=+1.0 (long), E=-1.0 (short)
        m0 = _ConstantScoreModel([5.0, 4.0, 3.0, 2.0, 1.0])
        # Fold 2 flips scores: E=+1.0 (long), A=-1.0 (short) -> turnover = 4.0 at boundary
        m2 = _ConstantScoreModel([1.0, 2.0, 3.0, 4.0, 5.0])
        torch.save(m0.state_dict(), models_dir / "best_model_fold_0.pt")
        torch.save(m0.state_dict(), models_dir / "best_model_fold_1.pt")
        torch.save(m2.state_dict(), models_dir / "best_model_fold_2.pt")

        # Manual 6-tuple splits with 2-day contiguous untouched test windows
        def _s(idx):
            return valid_dates[idx].strftime("%Y-%m-%d")

        splits = [
            (_s(0), _s(3), _s(5), _s(7), _s(10), _s(11)),
            (_s(0), _s(5), _s(7), _s(9), _s(12), _s(13)),
            (_s(0), _s(7), _s(9), _s(11), _s(14), _s(15)),
        ]

        backtester = Backtester(
            model=_ConstantScoreModel([0.0] * 5),
            dataset=ds,
            universe=UniverseManager(tickers=tickers),
            constructor=QuintilePortfolioConstructor(
                num_quantiles=5, gross_exposure=2.0, net_exposure_target=0.0
            ),
            config=config,
            device=torch.device("cpu"),
            features_path=str(features_path),
            models_dir=str(models_dir),
            rankings_path=None,
        )

        returns_series, _ = backtester.run_full_backtest(splits)
        assert len(returns_series) == 6

        # tc_bps = 10/10000 = 0.001; borrow_daily = 0.252/252 = 0.001
        # Day 0 (Fold 0 Day 0): pos_pnl=0.03, borrow=0.001, setup_tc=2.0*0.001=0.002 -> 0.027
        assert returns_series.iloc[0] == pytest.approx(0.027, abs=1e-9)
        # Day 1 (Fold 0 Day 1): same weights -> turnover=0 -> 0.029
        assert returns_series.iloc[1] == pytest.approx(0.029, abs=1e-9)
        # Day 2 (Fold 1 Day 0): carried weights unchanged across fold boundary -> 0.029 (NOT 0.027!)
        assert returns_series.iloc[2] == pytest.approx(0.029, abs=1e-9)
        assert returns_series.iloc[3] == pytest.approx(0.029, abs=1e-9)
        # Day 4 (Fold 2 Day 0): weights flip A:+1->-1, E:-1->+1 -> turnover=4.0, tc=0.004
        # pos_pnl = (-1)*(0.02) + (+1)*(-0.01) = -0.03; borrow=0.001; tc=0.004 -> -0.035
        assert returns_series.iloc[4] == pytest.approx(-0.035, abs=1e-9)
        # Day 5 (Fold 2 Day 1): same flipped weights -> turnover=0 -> -0.031
        assert returns_series.iloc[5] == pytest.approx(-0.031, abs=1e-9)
