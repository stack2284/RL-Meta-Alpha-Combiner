# src/training/validation.py
import logging
from typing import List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class PurgedWalkForwardCV:
    def __init__(
        self,
        start_date: str,
        end_date: str,
        n_splits: int = 3,
        train_days: int = 500,
        val_days: int = 100,
        test_days: int = 100,
        embargo_days: int = 5,
    ):
        """
        Creates expanding-window splits with separate early-stopping validation
        and untouched out-of-sample test windows, each separated by a purged
        embargo gap.
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.n_splits = n_splits
        self.train_days = train_days
        self.val_days = val_days
        self.test_days = test_days
        self.embargo_days = embargo_days

    def get_splits(
        self, dates: pd.DatetimeIndex
    ) -> List[Tuple[str, str, str, str, str, str]]:
        """
        Returns a list of
        (train_start, train_end, val_start, val_end, test_start, test_end)
        date strings.

        Within each fold: train < embargo < val < embargo < test.
        Across folds: test windows advance by `test_days` with no overlap.
        """
        splits: List[Tuple[str, str, str, str, str, str]] = []

        valid_dates = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
        valid_dates = valid_dates[
            (valid_dates >= self.start_date) & (valid_dates <= self.end_date)
        ]

        min_required = (
            self.train_days
            + self.embargo_days
            + self.val_days
            + self.embargo_days
            + 1
        )
        if len(valid_dates) < min_required:
            logger.warning("Not enough dates for the requested CV splits!")
            return splits

        current_train_start = valid_dates[0]

        for i in range(self.n_splits):
            train_end_idx = self.train_days - 1 + (i * self.test_days)
            val_start_idx = train_end_idx + self.embargo_days + 1
            val_end_idx = val_start_idx + self.val_days - 1
            test_start_idx = val_end_idx + self.embargo_days + 1

            if test_start_idx >= len(valid_dates):
                break

            test_end_idx = min(len(valid_dates) - 1, test_start_idx + self.test_days - 1)

            splits.append(
                (
                    current_train_start.strftime("%Y-%m-%d"),
                    valid_dates[train_end_idx].strftime("%Y-%m-%d"),
                    valid_dates[val_start_idx].strftime("%Y-%m-%d"),
                    valid_dates[val_end_idx].strftime("%Y-%m-%d"),
                    valid_dates[test_start_idx].strftime("%Y-%m-%d"),
                    valid_dates[test_end_idx].strftime("%Y-%m-%d"),
                )
            )

            if test_end_idx == len(valid_dates) - 1:
                break

        return splits
