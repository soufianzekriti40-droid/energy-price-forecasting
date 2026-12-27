"""Split every prediction into the contributions of the single features (SHAP).

The contributions explain the model, not the electricity market: they show what
the model reacted to, which is not necessarily what caused the price.
"""

import pandas as pd
import shap

from energy_forecast.models.boosting import YESTERDAY, PriceModel
from energy_forecast.models.walk_forward import month_labels


def explain(model, features: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Return the base value and one contribution per feature and hour (EUR/MWh).

    For every hour: base value + sum of its contributions = prediction.
    """
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(features)
    base = float(pd.Series(explainer.expected_value).iloc[0])
    return base, pd.DataFrame(values, index=features.index, columns=features.columns)


def explain_price_model(model: PriceModel, features: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Explain the average of the two models: average their explanations.

    The change model starts from yesterday's price. That part of its prediction is
    credited to yesterday's price, measured against its mean in the training data.
    """
    level_base, level = explain(model.level, features)
    change_base, change = explain(model.change, features)
    change[YESTERDAY] += features[YESTERDAY] - model.mean_yesterday
    base = (level_base + change_base + model.mean_yesterday) / 2
    return base, (level + change) / 2


def explain_monthly(models: dict, features: pd.DataFrame, tz: str):
    """Explain every hour with the model of its own month.

    Returns the base value of each hour (it differs between the models) and the
    contributions.
    """
    months = month_labels(features.index, tz)
    bases, parts = [], []
    for month in months.unique():
        base, part = explain_price_model(models[month], features[months == month])
        bases.append(pd.Series(base, index=part.index))
        parts.append(part)
    return pd.concat(bases), pd.concat(parts)


def importance(contributions: pd.DataFrame) -> pd.Series:
    """Mean size of the contribution per feature (sign ignored), largest first."""
    return contributions.abs().mean().sort_values(ascending=False)


def explain_day(
    contributions: pd.DataFrame, features: pd.DataFrame, day: str, tz: str
) -> pd.DataFrame:
    """Mean contribution and mean feature value on one local day, strongest first."""
    selected = contributions.index.tz_convert(tz).strftime("%Y-%m-%d") == day
    if not selected.any():
        raise ValueError(f"No hours to explain on {day}")
    result = pd.DataFrame(
        {
            "mean_value": features[selected].mean(),
            "contribution": contributions[selected].mean(),
        }
    )
    return result.sort_values("contribution", key=abs, ascending=False)
