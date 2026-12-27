# src/losses/ic_loss.py
import torch
import torch.nn as nn

class ICLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        predictions: [B, N]
        targets: [B, N]
        
        Computes the Pearson correlation cross-sectionally per day, 
        then returns -mean(IC) because we want to maximize IC (minimize negative IC).
        """
        B, N = predictions.shape
        ic_values = []

        for b in range(B):
            pred = predictions[b]
            target = targets[b]
            finite = torch.isfinite(pred) & torch.isfinite(target)
            if finite.sum() < 2:
                continue
            pred = pred[finite]
            target = target[finite]

            pred_centered = pred - pred.mean()
            target_centered = target - target.mean()

            cov = (pred_centered * target_centered).sum()
            pred_std = torch.sqrt((pred_centered ** 2).sum() + 1e-8)
            target_std = torch.sqrt((target_centered ** 2).sum() + 1e-8)
            ic = cov / (pred_std * target_std)
            if torch.isfinite(ic):
                ic_values.append(ic)

        if not ic_values:
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        return -torch.stack(ic_values).mean()

def _average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Compute average-tie ranks (0-based Spearman midranks) on CPU float64."""
    order = torch.argsort(values)
    sorted_vals = values[order]
    _, counts = torch.unique_consecutive(sorted_vals, return_counts=True)
    ends = torch.cumsum(counts, dim=0)
    starts = ends - counts
    midranks = starts.to(torch.float64) + 0.5 * (counts.to(torch.float64) - 1.0)
    sorted_ranks = torch.repeat_interleave(midranks, counts)
    ranks = torch.empty_like(sorted_ranks)
    ranks[order] = sorted_ranks
    return ranks


def compute_rank_ic(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Helper function to compute Rank IC (Spearman) for logging.
    Not differentiable (cannot backprop through ranking), used for evaluation only.
    Uses average-tie ranking and scores zero-variance predictions/targets as 0.0.
    """
    B, _ = predictions.shape
    rank_ic_sum = 0.0
    valid_batches = 0

    for b in range(B):
        pred = predictions[b]
        target = targets[b]
        finite = torch.isfinite(pred) & torch.isfinite(target)
        if finite.sum() < 2:
            continue
        pred = pred[finite].detach().cpu()
        target = target[finite].detach().cpu()

        pred_ranks = _average_ranks(pred)
        target_ranks = _average_ranks(target)

        pred_centered = pred_ranks - pred_ranks.mean()
        target_centered = target_ranks - target_ranks.mean()

        pred_ss = (pred_centered ** 2).sum()
        target_ss = (target_centered ** 2).sum()
        if pred_ss <= 0.0 or target_ss <= 0.0:
            valid_batches += 1
            continue

        cov = (pred_centered * target_centered).sum()
        rank_ic = cov / torch.sqrt(pred_ss * target_ss)
        if torch.isfinite(rank_ic):
            rank_ic_sum += rank_ic.item()
            valid_batches += 1

    if valid_batches == 0:
        return 0.0

    return rank_ic_sum / valid_batches
