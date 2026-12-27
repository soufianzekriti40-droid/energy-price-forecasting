"""Gradient boosting model: learns from the training rows, predicts any hour."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def fit_model(
    features: pd.DataFrame, target: pd.Series, train_rows: pd.Series, params: dict
) -> HistGradientBoostingRegressor:
    """Train on the selected rows only. Empty feature values are handled by the model."""
    if not train_rows.any():
        raise ValueError("No training rows selected")
    model = HistGradientBoostingRegressor(**params)
    return model.fit(features[train_rows], target[train_rows])


def predict(model: HistGradientBoostingRegressor, features: pd.DataFrame) -> pd.Series:
    """Return a prediction for every row, with the same timestamps.

    Predictions for the training rows are too good to be meaningful; judge the
    model only on later periods.
    """
    return pd.Series(model.predict(features), index=features.index)
