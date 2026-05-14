# src/training/trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
import wandb
import logging
import numpy as np
from tqdm import tqdm
from pathlib import Path

from src.losses.rank_loss import PairwiseRankLoss
from src.losses.ic_loss import ICLoss, compute_rank_ic

logger = logging.getLogger(__name__)


class STGNNTrainer:
    def __init__(self, model, config, device='cpu'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # Losses
        self.rank_criterion = PairwiseRankLoss()
        self.ic_criterion = ICLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config['training']['learning_rate'], 
            weight_decay=config['training']['weight_decay']
        )
        
        # Scheduler will be initialized per-fold (needs steps_per_epoch)
        self.scheduler = None
        
        self.best_val_ic = -float('inf')
        self.patience_counter = 0
        
        # Online learning decay rate
        self.decay_rate = config['training'].get('sample_decay_rate', 0.001)

    def _init_scheduler(self, steps_per_epoch: int):
        """Initialize OneCycleLR scheduler. Must be called after dataloader is known."""
        sched_cfg = self.config['training'].get('scheduler', {})
        total_steps = steps_per_epoch * self.config['training']['epochs']
        
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=sched_cfg.get('max_lr', 0.003),
            total_steps=total_steps,
            pct_start=sched_cfg.get('pct_start', 0.2),
            anneal_strategy='cos',
            div_factor=25.0,    # initial_lr = max_lr / 25
            final_div_factor=1e4  # final_lr = max_lr / 1e4
        )
        logger.info(f"Initialized OneCycleLR: max_lr={sched_cfg.get('max_lr', 0.003)}, "
                     f"total_steps={total_steps}")

    def _compute_turnover_penalty(self, scores: torch.Tensor, dates: list) -> torch.Tensor:
        """
        Penalizes wild day-to-day fluctuations in predicted scores.
        Assumes the batch is sorted chronologically.
        """
        if len(scores) < 2:
            return torch.tensor(0.0, device=self.device)
            
        # Sort batch by date
        sorted_indices = np.argsort([d.timestamp() for d in dates])
        sorted_scores = scores[sorted_indices]
        
        # Calculate day-to-day L1 difference
        diff = torch.abs(sorted_scores[1:] - sorted_scores[:-1])
        return diff.mean()

    def _compute_sample_weights(self, dates: list) -> torch.Tensor:
        """
        Exponential decay weighting: recent samples weighted higher.
        Implements Improvement #9 from the plan.
        """
        if not dates:
            return torch.ones(1, device=self.device)
        
        # Convert dates to days-from-most-recent
        max_ts = max(d.timestamp() for d in dates)
        days_from_present = torch.tensor(
            [(max_ts - d.timestamp()) / 86400.0 for d in dates],
            device=self.device, dtype=torch.float32
        )
        weights = torch.exp(-self.decay_rate * days_from_present)
        return weights / weights.sum()  # Normalize

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        total_ic = 0.0
        
        w_rank = self.config['training']['loss_weights']['rank_loss']
        w_ic = self.config['training']['loss_weights']['ic_loss']
        w_turnover = self.config['training']['loss_weights']['turnover_penalty']
        
        for batch in tqdm(dataloader, desc="Training", leave=False):
            # Move data to device
            x_window = batch['x_window'].to(self.device)
            y = batch['y'].to(self.device)
            edge_indices = [e.to(self.device) for e in batch['edge_indices']]
            edge_types = [e.to(self.device) for e in batch['edge_types']]
            
            self.optimizer.zero_grad()
            
            # Forward pass
            scores = self.model(x_window, edge_indices, edge_types)
            
            # Compute losses
            rank_loss = self.rank_criterion(scores, y)
            ic_loss = self.ic_criterion(scores, y) 
            turnover_loss = self._compute_turnover_penalty(scores, batch['dates'])
            
            # Combine with weights
            loss = (w_rank * rank_loss) + (w_ic * ic_loss) + (w_turnover * turnover_loss)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['training']['max_grad_norm']
            )
            
            self.optimizer.step()
            
            # Step the scheduler per batch (OneCycleLR is step-based)
            if self.scheduler is not None:
                self.scheduler.step()
            
            total_loss += loss.item()
            total_ic += -ic_loss.item()  # Revert negative for logging actual IC
            
        return total_loss / len(dataloader), total_ic / len(dataloader)

    @torch.no_grad()
    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        total_ic = 0.0
        total_rank_ic = 0.0
        
        w_rank = self.config['training']['loss_weights']['rank_loss']
        w_ic = self.config['training']['loss_weights']['ic_loss']
        
        for batch in dataloader:
            x_window = batch['x_window'].to(self.device)
            y = batch['y'].to(self.device)
            edge_indices = [e.to(self.device) for e in batch['edge_indices']]
            edge_types = [e.to(self.device) for e in batch['edge_types']]
            
            scores = self.model(x_window, edge_indices, edge_types)
            
            rank_loss = self.rank_criterion(scores, y)
            ic_loss = self.ic_criterion(scores, y)
            
            loss = (w_rank * rank_loss) + (w_ic * ic_loss)
            
            total_loss += loss.item()
            total_ic += -ic_loss.item()
            total_rank_ic += compute_rank_ic(scores, y)
            
        n = max(len(dataloader), 1)
        return total_loss / n, total_ic / n, total_rank_ic / n

    def train(self, train_loader, val_loader, fold_idx=0):
        logger.info(f"Starting training on device: {self.device}")
        
        # Initialize scheduler for this fold
        self._init_scheduler(steps_per_epoch=len(train_loader))
        
        # Reset early stopping state for new fold
        self.best_val_ic = -float('inf')
        self.patience_counter = 0
        
        for epoch in range(self.config['training']['epochs']):
            train_loss, train_ic = self.train_epoch(train_loader)
            val_loss, val_ic, val_rank_ic = self.evaluate(val_loader)
            
            # Current learning rate for logging
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log to Weights & Biases
            if wandb.run is not None:
                wandb.log({
                    f"Fold_{fold_idx}/train_loss": train_loss,
                    f"Fold_{fold_idx}/train_ic": train_ic,
                    f"Fold_{fold_idx}/val_loss": val_loss,
                    f"Fold_{fold_idx}/val_ic": val_ic,
                    f"Fold_{fold_idx}/val_rank_ic": val_rank_ic,
                    f"Fold_{fold_idx}/learning_rate": current_lr,
                    "epoch": epoch
                })
            
            logger.info(
                f"Epoch {epoch+1:02d} | LR: {current_lr:.6f} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val IC: {val_ic:.4f} | Val RankIC: {val_rank_ic:.4f}"
            )
            
            # Early Stopping Check (based on validation RankIC)
            if val_rank_ic > self.best_val_ic:
                self.best_val_ic = val_rank_ic
                self.patience_counter = 0
                
                # Save best model
                save_dir = Path("data/processed/models")
                save_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.model.state_dict(), 
                    save_dir / f"best_model_fold_{fold_idx}.pt"
                )
                logger.info(f"--> Saved new best model (Val RankIC: {val_rank_ic:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config['training']['early_stopping_patience']:
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break