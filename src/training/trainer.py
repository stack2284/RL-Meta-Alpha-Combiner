# src/training/trainer.py
import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from src.losses.rank_loss import PairwiseRankLoss
from src.losses.ic_loss import ICLoss, compute_rank_ic

logger = logging.getLogger(__name__)


class STGNNTrainer:
    def __init__(
        self,
        model,
        config,
        device='cpu',
        trading_dates: Optional[Iterable] = None,
        save_dir: str = "data/processed/models",
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.save_dir = Path(save_dir)
        self.use_wandb = bool(config['training'].get('use_wandb', False))

        # Losses
        self.rank_criterion = PairwiseRankLoss()
        self.ic_criterion = ICLoss()

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
        )

        # Scheduler will be initialized per-fold (needs steps_per_epoch)
        self.scheduler = None

        self.best_val_ic = -float('inf')
        self.patience_counter = 0

        # Online learning decay rate
        self.decay_rate = config['training'].get('sample_decay_rate', 0.001)

        # Optional trading calendar for exact consecutive-day detection across holidays
        self.date_to_idx: Optional[Dict[pd.Timestamp, int]] = None
        if trading_dates is not None:
            ordered = sorted({self._normalize_date(d) for d in trading_dates})
            self.date_to_idx = {ts: idx for idx, ts in enumerate(ordered)}

    @staticmethod
    def _normalize_date(date) -> pd.Timestamp:
        ts = pd.Timestamp(date)
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts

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
            final_div_factor=1e4,  # final_lr = max_lr / 1e4
        )
        logger.info(
            f"Initialized OneCycleLR: max_lr={sched_cfg.get('max_lr', 0.003)}, "
            f"total_steps={total_steps}"
        )

    def _compute_turnover_penalty(
        self,
        scores: torch.Tensor,
        dates: list,
        date_to_idx: Optional[Dict[pd.Timestamp, int]] = None,
    ) -> torch.Tensor:
        """
        Penalizes day-to-day fluctuations in predicted scores ONLY across
        consecutive trading days (ignoring multi-day gaps from shuffled or
        incomplete batches).
        """
        if len(scores) < 2 or len(dates) < 2:
            return scores.sum() * 0.0

        norm_dates = [self._normalize_date(d) for d in dates]
        sorted_indices = sorted(range(len(norm_dates)), key=norm_dates.__getitem__)
        sorted_dates = [norm_dates[i] for i in sorted_indices]
        sorted_scores = scores[sorted_indices]

        lookup = date_to_idx if date_to_idx is not None else self.date_to_idx
        consecutive_diffs = []
        for k in range(len(sorted_dates) - 1):
            d_prev = sorted_dates[k]
            d_next = sorted_dates[k + 1]
            if lookup is not None and d_prev in lookup and d_next in lookup:
                is_consecutive = (lookup[d_next] - lookup[d_prev]) == 1
            else:
                is_consecutive = int(np.busday_count(d_prev.date(), d_next.date())) == 1

            if is_consecutive:
                consecutive_diffs.append(torch.abs(sorted_scores[k + 1] - sorted_scores[k]))

        if not consecutive_diffs:
            return scores.sum() * 0.0

        return torch.stack(consecutive_diffs).mean()

    def _compute_sample_weights(self, dates: list) -> torch.Tensor:
        """
        Exponential decay weighting: recent samples weighted higher.
        """
        if not dates:
            return torch.ones(1, device=self.device)

        max_ts = max(d.timestamp() for d in dates)
        days_from_present = torch.tensor(
            [(max_ts - d.timestamp()) / 86400.0 for d in dates],
            device=self.device,
            dtype=torch.float32,
        )
        weights = torch.exp(-self.decay_rate * days_from_present)
        return weights / weights.sum()

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        total_ic = 0.0

        w_rank = self.config['training']['loss_weights']['rank_loss']
        w_ic = self.config['training']['loss_weights']['ic_loss']
        w_turnover = self.config['training']['loss_weights']['turnover_penalty']

        for batch in tqdm(dataloader, desc="Training", leave=False):
            x_window = batch['x_window'].to(self.device)
            y = batch['y'].to(self.device)
            edge_indices = [e.to(self.device) for e in batch['edge_indices']]
            edge_types = [e.to(self.device) for e in batch['edge_types']]

            self.optimizer.zero_grad()

            scores = self.model(x_window, edge_indices, edge_types)

            rank_loss = self.rank_criterion(scores, y)
            ic_loss = self.ic_criterion(scores, y)
            turnover_loss = self._compute_turnover_penalty(scores, batch['dates'])

            loss = (w_rank * rank_loss) + (w_ic * ic_loss) + (w_turnover * turnover_loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training']['max_grad_norm'],
            )

            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.item()
            total_ic += -ic_loss.item()

        n = max(len(dataloader), 1)
        return total_loss / n, total_ic / n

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

        if len(train_loader) == 0:
            logger.warning(f"Empty train_loader for fold {fold_idx}; skipping.")
            return

        # Initialize scheduler for this fold
        self._init_scheduler(steps_per_epoch=len(train_loader))

        # Reset early stopping state for new fold
        self.best_val_ic = -float('inf')
        self.patience_counter = 0

        for epoch in range(self.config['training']['epochs']):
            train_loss, train_ic = self.train_epoch(train_loader)
            val_loss, val_ic, val_rank_ic = self.evaluate(val_loader)

            current_lr = self.optimizer.param_groups[0]['lr']

            if self.use_wandb and wandb is not None and wandb.run is not None:
                wandb.log({
                    f"Fold_{fold_idx}/train_loss": train_loss,
                    f"Fold_{fold_idx}/train_ic": train_ic,
                    f"Fold_{fold_idx}/val_loss": val_loss,
                    f"Fold_{fold_idx}/val_ic": val_ic,
                    f"Fold_{fold_idx}/val_rank_ic": val_rank_ic,
                    f"Fold_{fold_idx}/learning_rate": current_lr,
                    "epoch": epoch,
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

                self.save_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    self.model.state_dict(),
                    self.save_dir / f"best_model_fold_{fold_idx}.pt",
                )
                logger.info(f"--> Saved new best model (Val RankIC: {val_rank_ic:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config['training']['early_stopping_patience']:
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break
