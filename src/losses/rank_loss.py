import torch 
import torch.nn as nn 

class PairwiseRankLoss(nn.Module) : 
    def __init__ (self , margin=0.0) : 
        super().__init__() 
        self.margin = margin 
    
    def forward(self , predictions : torch.Tensor , targets : torch.Tensor) -> torch.Tensor :
        B ,N = predictions.shape 
        loss = torch.tensor(0.0, device=predictions.device)
        valid_batches = 0 

        for b in range(B) : 
            pred = predictions[b] 
            target = targets[b] 
            finite = torch.isfinite(pred) & torch.isfinite(target)
            if finite.sum() < 2:
                continue
            pred = pred[finite]
            target = target[finite]

            # create n x n Diffrence matrix 
            # pred_diff[i , j] = pred[i] - pred[j] 

            pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0) 

            target_diff = target.unsqueeze(1) - target.unsqueeze(0) 

            mask = target_diff > 0 

            if not mask.any() : 
                continue 
            penalty = torch.relu(self.margin - pred_diff) 
            batch_loss = (penalty * mask).sum() / mask.sum().clamp_min(1)
            loss += batch_loss 
            valid_batches += 1 

        if valid_batches == 0 : 
            return torch.tensor(0.0 , device=predictions.device , requires_grad=True) 
        
        return loss / valid_batches 
