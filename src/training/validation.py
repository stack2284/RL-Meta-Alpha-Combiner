# src/training/validation.py
import pandas as pd
import logging
from typing import List, Tuple
from datetime import timedelta

logger = logging.getLogger(__name__)

class PurgedWalkForwardCV:
    def __init__(self, 
                 start_date: str, 
                 end_date: str, 
                 n_splits: int = 3, 
                 train_days: int = 500, 
                 val_days: int = 100, 
                 embargo_days: int = 5):
        """
        Creates expanding window splits with a purged gap.
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.n_splits = n_splits
        self.train_days = train_days
        self.val_days = val_days
        self.embargo_days = embargo_days

    def get_splits(self, dates: pd.DatetimeIndex) -> List[Tuple[str, str, str, str]]:
        """
        Returns a list of (train_start, train_end, val_start, val_end) strings.
        """
        splits = []
        
        # Filter dates to our overall range
        valid_dates = dates[(dates >= self.start_date) & (dates <= self.end_date)]
        
        if len(valid_dates) < (self.train_days + self.embargo_days + self.val_days):
            logger.warning("Not enough dates for the requested CV splits!")
            return splits
            
        current_train_start = valid_dates[0]
        
        for i in range(self.n_splits):
            # Advance the end of the training window
            train_end_idx = min(len(valid_dates) - 1, self.train_days + (i * self.val_days))
            current_train_end = valid_dates[train_end_idx]
            
            # Apply embargo
            val_start_idx = min(len(valid_dates) - 1, train_end_idx + self.embargo_days)
            current_val_start = valid_dates[val_start_idx]
            
            # Set validation end
            val_end_idx = min(len(valid_dates) - 1, val_start_idx + self.val_days)
            current_val_end = valid_dates[val_end_idx]
            
            splits.append((
                current_train_start.strftime('%Y-%m-%d'),
                current_train_end.strftime('%Y-%m-%d'),
                current_val_start.strftime('%Y-%m-%d'),
                current_val_end.strftime('%Y-%m-%d')
            ))
            
            # If we've reached the end of the available data, stop creating splits
            if val_end_idx == len(valid_dates) - 1:
                break
                
        return splits