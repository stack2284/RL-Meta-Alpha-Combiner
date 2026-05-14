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

def compute_rank_ic(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Helper function to compute Rank IC (Spearman) for logging.
    Not differentiable (cannot backprop through argsort), used for evaluation only.
    """
    B, N = predictions.shape
    rank_ic_sum = 0.0
    
    for b in range(B):
        # argsort() twice gives the rank of each element
        pred_ranks = predictions[b].argsort().argsort().float()
        target_ranks = targets[b].argsort().argsort().float()
        
        pred_centered = pred_ranks - pred_ranks.mean()
        target_centered = target_ranks - target_ranks.mean()
        
        cov = (pred_centered * target_centered).sum()
        pred_std = torch.sqrt((pred_centered ** 2).sum() + 1e-8)
        target_std = torch.sqrt((target_centered ** 2).sum() + 1e-8)
        
        rank_ic = cov / (pred_std * target_std)
        rank_ic_sum += rank_ic.item()
        
    return rank_ic_sum / B
