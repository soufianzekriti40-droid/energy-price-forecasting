"""Monthly retraining: every month is predicted by a model that knows only the past."""

import logging

import pandas as pd

from energy_forecast.models.boosting import fit_price_model

logger = logging.getLogger(__name__)


def month_labels(index: pd.DatetimeIndex, tz: str) -> pd.Series:
    """The local calendar month of every hour, for example '2025-01'."""
    return pd.Series(index.tz_convert(tz).strftime("%Y-%m"), index=index)


def predict_monthly(
    features: pd.DataFrame,
    target: pd.Series,
    usable_rows: pd.Series,
    predict_rows: pd.Series,
    params: dict,
    tz: str,
) -> tuple[pd.DataFrame, dict]:
    """Return the predictions of both parts of the model, and the model of every month.

    For each month, the model is trained on all usable rows before that month
    begins. Hours outside predict_rows stay empty.
    """
    months = month_labels(features.index, tz)
    prediction = pd.DataFrame(float("nan"), index=features.index, columns=["level", "change"])
    models = {}
    for month in months[predict_rows].unique():
        start = pd.Timestamp(f"{month}-01", tz=tz)
        train_rows = usable_rows & (features.index < start)
        models[month] = fit_price_model(features, target, train_rows, params)
        selected = predict_rows & (months == month)
        prediction.loc[selected] = models[month].predict_parts(features[selected])
        logger.info("Predicted %s after training on %d hours", month, train_rows.sum())
    return prediction, models
