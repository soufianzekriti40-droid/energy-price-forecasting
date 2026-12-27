"""Gradient boosting models: learn from the training rows, predict any hour."""

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

YESTERDAY = "price_lag_1d"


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


@dataclass
class PriceModel:
    """Two models that look at the same features and whose predictions are averaged.

    One predicts the price itself, the other the change against the same hour
    yesterday. The second one follows when the general price level moves.
    """

    level: HistGradientBoostingRegressor
    change: HistGradientBoostingRegressor
    mean_yesterday: float  # over the training rows; needed to explain predictions

    def predict_parts(self, features: pd.DataFrame) -> pd.DataFrame:
        """The prediction of each of the two models, both as a price."""
        return pd.DataFrame(
            {
                "level": predict(self.level, features),
                "change": features[YESTERDAY] + predict(self.change, features),
            }
        )

    def predict(self, features: pd.DataFrame) -> pd.Series:
        return self.predict_parts(features).mean(axis=1, skipna=False)


def fit_price_model(
    features: pd.DataFrame, target: pd.Series, train_rows: pd.Series, params: dict
) -> PriceModel:
    """Train both models on the selected rows only."""
    yesterday = features[YESTERDAY]
    return PriceModel(
        level=fit_model(features, target, train_rows, params),
        change=fit_model(features, target - yesterday, train_rows, params),
        mean_yesterday=float(yesterday[train_rows].mean()),
    )
