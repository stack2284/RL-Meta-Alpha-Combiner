# tests/test_losses.py
"""Tests for loss functions: pairwise rank loss and IC loss."""
import pytest
import torch
from src.losses.rank_loss import PairwiseRankLoss
from src.losses.ic_loss import ICLoss, compute_rank_ic

class TestPairwiseRankLoss:
    def test_perfect_ranking_zero_loss(self):
        loss_fn = PairwiseRankLoss(margin=0.0)
        pred = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
        targ = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
        assert loss_fn(pred, targ).item() == pytest.approx(0.0, abs=1e-6)

    def test_reversed_ranking_high_loss(self):
        loss_fn = PairwiseRankLoss(margin=0.0)
        pred = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        targ = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
        assert loss_fn(pred, targ).item() > 0

    def test_gradient_exists(self):
        loss_fn = PairwiseRankLoss()
        pred = torch.randn(2, 10, requires_grad=True)
        targ = torch.randn(2, 10)
        loss_fn(pred, targ).backward()
        assert pred.grad is not None

    def test_handles_nan(self):
        loss_fn = PairwiseRankLoss()
        pred = torch.tensor([[1.0, float('nan'), 3.0, 4.0, 5.0]])
        targ = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
        assert torch.isfinite(loss_fn(pred, targ))

class TestICLoss:
    def test_perfect_ic(self):
        loss_fn = ICLoss()
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        assert loss_fn(x, x).item() == pytest.approx(-1.0, abs=0.01)

    def test_ic_range(self):
        loss_fn = ICLoss()
        for _ in range(10):
            ic = -loss_fn(torch.randn(1, 50), torch.randn(1, 50)).item()
            assert -1.01 <= ic <= 1.01

    def test_gradient_exists(self):
        loss_fn = ICLoss()
        pred = torch.randn(2, 20, requires_grad=True)
        loss_fn(pred, torch.randn(2, 20)).backward()
        assert pred.grad is not None

class TestRankIC:
    def test_perfect_rank(self):
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        y = torch.tensor([[10.0, 20.0, 30.0, 40.0, 50.0]])
        assert compute_rank_ic(x, y) == pytest.approx(1.0, abs=0.01)

    def test_handles_nan(self):
        x = torch.tensor([
            [1.0, float('nan'), 3.0, 4.0, 5.0],
            [float('nan'), float('nan'), float('nan'), float('nan'), float('nan')],
        ])
        y = torch.tensor([
            [10.0, 20.0, 30.0, 40.0, 50.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ])
        # Second batch row is all-NaN and must be skipped, not averaged in as 0
        assert compute_rank_ic(x, y) == pytest.approx(1.0, abs=0.01)

    def test_constant_predictions_return_zero(self):
        const_pred = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5]])
        target = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        assert compute_rank_ic(const_pred, target) == pytest.approx(0.0, abs=1e-8)
        assert compute_rank_ic(target, const_pred) == pytest.approx(0.0, abs=1e-8)

    def test_ties_use_average_ranks(self):
        pred = torch.tensor([[1.0, 1.0, 2.0, 3.0]])
        target = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        assert compute_rank_ic(pred, target) == pytest.approx(0.9 ** 0.5, abs=1e-6)
