"""Split every prediction into the contributions of the single features (SHAP).

The contributions explain the model, not the electricity market: they show what
the model reacted to, which is not necessarily what caused the price.
"""

import pandas as pd
import shap


def explain(model, features: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Return the base value and one contribution per feature and hour (EUR/MWh).

    For every hour: base value + sum of its contributions = prediction.
    """
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(features)
    base = float(pd.Series(explainer.expected_value).iloc[0])
    return base, pd.DataFrame(values, index=features.index, columns=features.columns)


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
