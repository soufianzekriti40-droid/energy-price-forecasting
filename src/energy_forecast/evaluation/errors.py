"""Break the forecast error down: in which situations is a method wrong?"""

import pandas as pd


def add_context(predictions: pd.DataFrame, method: str, tz: str, bands: list[float]):
    """Add the error and the situation (hour, month, day type, price band) to each hour.

    The error is prediction minus actual price: positive means predicted too high.
    """
    local = predictions.index.tz_convert(tz)
    error = predictions[method] - predictions["actual"]
    edges = [float("-inf"), *bands, float("inf")]
    labels = (
        [f"below {bands[0]:g}"]
        + [f"{low:g} to {high:g}" for low, high in zip(bands[:-1], bands[1:], strict=True)]
        + [f"{bands[-1]:g} and more"]
    )
    return pd.DataFrame(
        {
            "actual": predictions["actual"],
            "predicted": predictions[method],
            "error": error,
            "abs_error": error.abs(),
            "hour": local.hour,
            "month": local.month,
            "day": local.strftime("%Y-%m-%d"),
            "day_type": ["weekend" if day >= 5 else "weekday" for day in local.day_of_week],
            # Lower edge included: a price of exactly 0 is not negative.
            "price_band": pd.cut(predictions["actual"], edges, right=False, labels=labels),
        },
        index=predictions.index,
    )


def errors_by(context: pd.DataFrame, column: str) -> pd.DataFrame:
    """Hours, mean price, MAE, bias and share of the total error for each group."""
    groups = context.groupby(column, observed=True)
    result = pd.DataFrame(
        {
            "hours": groups.size(),
            "mean_price": groups["actual"].mean(),
            "mae": groups["abs_error"].mean(),
            "bias": groups["error"].mean(),
        }
    )
    result["share_of_error"] = groups["abs_error"].sum() / context["abs_error"].sum()
    return result


def worst_days(context: pd.DataFrame, count: int) -> pd.DataFrame:
    """The days with the largest mean absolute error."""
    result = errors_by(context, "day").drop(columns="share_of_error")
    result["max_price"] = context.groupby("day")["actual"].max()
    return result.nlargest(count, "mae")
