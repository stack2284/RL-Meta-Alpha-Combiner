#!/usr/bin/env python3
# scripts/train.py
"""
Main training entry point for the ST-GNN Statistical Arbitrage model.
Implements purged walk-forward cross-validation with W&B logging.

Usage:
    python -m scripts.train
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path BEFORE any src imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import torch
from torch.utils.data import DataLoader, Subset
import pandas as pd
import wandb
import logging

from src.data.dataset import STGNNDataset, stgnn_collate_fn
from src.models.stgnn import STGNN
from src.training.trainer import STGNNTrainer
from src.training.validation import PurgedWalkForwardCV
from src.utils.helpers import get_device, set_seed

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path="configs/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    
    # Reproducibility
    set_seed(42)
    
    # Device setup (auto-detects MPS, CUDA, or CPU)
    device = get_device()

    # Initialize Weights & Biases
    wandb.init(
        project="stgnn-stat-arb",
        config=config,
        name="multi-relational-rgat-run1"
    )

    # Load full dataset
    logger.info("Loading full dataset into memory...")
    full_dataset = STGNNDataset(
        lookback_window=config['data']['lookback_window']
    )
    
    # Map dates to dataset indices for our CV splitter
    valid_dates_set = set(
        full_dataset.dates[i] for i in full_dataset.valid_indices
    )
    date_to_valid_pos = {}
    pos = 0
    for i in full_dataset.valid_indices:
        date_to_valid_pos[full_dataset.dates[i]] = pos
        pos += 1
    
    valid_dates_index = pd.DatetimeIndex(
        sorted(d for d in full_dataset.dates if d in valid_dates_set)
    )

    # Setup purged walk-forward CV
    cv = PurgedWalkForwardCV(
        start_date="2022-01-01",
        end_date="2025-01-01",
        n_splits=3,
        train_days=250,
        val_days=60,
        embargo_days=5
    )
    
    splits = cv.get_splits(valid_dates_index)
    logger.info(f"Generated {len(splits)} walk-forward splits.")

    # Training loop per fold
    for fold_idx, (t_start, t_end, v_start, v_end) in enumerate(splits):
        logger.info(f"\n{'='*60}\nFold {fold_idx + 1}/{len(splits)}\n{'='*60}")
        logger.info(f"Train: {t_start} → {t_end} | Val: {v_start} → {v_end}")
        
        # Get dataset positions for this fold
        train_positions = [
            date_to_valid_pos[d] 
            for d in valid_dates_index 
            if pd.Timestamp(t_start) <= d <= pd.Timestamp(t_end) and d in date_to_valid_pos
        ]
        val_positions = [
            date_to_valid_pos[d] 
            for d in valid_dates_index 
            if pd.Timestamp(v_start) <= d <= pd.Timestamp(v_end) and d in date_to_valid_pos
        ]
        
        if not train_positions or not val_positions:
            logger.warning(f"Empty train or val set for fold {fold_idx}. Skipping.")
            continue
        
        train_subset = Subset(full_dataset, train_positions)
        val_subset = Subset(full_dataset, val_positions)
        
        logger.info(f"Train samples: {len(train_subset)} | Val samples: {len(val_subset)}")
        
        # DataLoaders
        train_loader = DataLoader(
            train_subset, 
            batch_size=32, 
            shuffle=True, 
            collate_fn=stgnn_collate_fn,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_subset, 
            batch_size=32, 
            shuffle=False, 
            collate_fn=stgnn_collate_fn
        )
        
        # Initialize fresh model for this fold (from config)
        model = STGNN.from_config(config)
        
        trainer = STGNNTrainer(model, config, device=device)
        trainer.train(train_loader, val_loader, fold_idx=fold_idx)
        
    wandb.finish()
    logger.info("All folds completed. Training pipeline finished successfully.")


if __name__ == "__main__":
    main()
