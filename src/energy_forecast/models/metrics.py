"""Error measures for price forecasts."""

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    """Mean absolute error, in the unit of the price (EUR/MWh)."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: punishes large misses (price spikes) more than MAE."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def score(y: pd.Series, prediction: pd.Series, selected: pd.Series) -> dict[str, float]:
    """MAE, RMSE and the number of hours, for the selected rows only."""
    return {
        "mae": mae(y[selected], prediction[selected]),
        "rmse": rmse(y[selected], prediction[selected]),
        "hours": int(selected.sum()),
    }
