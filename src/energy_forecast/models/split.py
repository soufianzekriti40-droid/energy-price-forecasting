"""Chronological split of the hourly table into training, validation and test periods."""

import pandas as pd


def split_masks(
    index: pd.DatetimeIndex, train_end: str, valid_end: str, tz: str
) -> dict[str, pd.Series]:
    """Boolean masks for the three periods.

    Boundaries are local midnights, the upper bound is excluded. The split is by
    time, never random: a model must be judged on a future it has not seen.
    """
    first = pd.Timestamp(train_end, tz=tz)
    second = pd.Timestamp(valid_end, tz=tz)
    if first >= second:
        raise ValueError("train_end must be before valid_end")
    return {
        "train": pd.Series(index < first, index=index),
        "valid": pd.Series((index >= first) & (index < second), index=index),
        "test": pd.Series(index >= second, index=index),
    }
