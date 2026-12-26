"""Gradient boosting model: learns from the training rows, predicts every hour."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def fit_predict(
    features: pd.DataFrame, target: pd.Series, train_rows: pd.Series, params: dict
) -> pd.Series:
    """Train on the selected rows only and return a prediction for every row.

    Predictions for the training rows are too good to be meaningful; judge the
    model only on later periods. Empty feature values are handled by the model.
    """
    if not train_rows.any():
        raise ValueError("No training rows selected")
    model = HistGradientBoostingRegressor(**params)
    model.fit(features[train_rows], target[train_rows])
    return pd.Series(model.predict(features), index=features.index)
